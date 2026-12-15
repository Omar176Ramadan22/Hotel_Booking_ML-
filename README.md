# Hotel Booking Demand — End-to-End Machine Learning Project

CSE382 — Introduction to Machine Learning

This repository contains the team's end-to-end machine learning project using the **City Hotel (H2)** Hotel Booking Demand dataset.

## Required tasks

- ADR regression
- Booking cancellation classification (`IsCanceled`)
- Unsupervised clustering
- Dimensionality reduction where justified
- Model comparison
- Hyperparameter tuning
- Reproducible preprocessing and inference
- Final usable CLI or GUI/web/desktop application

## Dataset

- Dataset: City Hotel — H2
- Rows: 79,330 bookings
- Source variables: 31
- Required project dataset: `data/H2.csv`

The project specification requires H2 only and does not allow merging H1 and H2 for the required experiments.

## Repository structure

```text
hotel-booking-ml/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── .gitignore
├── data/
│   ├── H2.csv
│   └── README.md
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── regression/
│   ├── classification/
│   ├── clustering/
│   ├── tuning/
│   ├── evaluation/
│   └── inference/
├── artifacts/
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── results/
└── tests/
```

## Current status

### Milestone 1 — Data preparation and initial baseline experiments
- [x] Repository structure created
- [x] H2 dataset added
- [x] Initial EDA notebook created
- [ ] Data-quality analysis completed
- [ ] Preprocessing strategy finalized
- [ ] Feature engineering finalized
- [ ] Baseline experiments completed

### Milestone 2 — Complete final project
- [ ] Regression models
- [ ] Classification models
- [ ] Clustering
- [ ] Dimensionality reduction where justified
- [ ] Hyperparameter tuning
- [ ] Model comparison
- [ ] Leakage audit
- [ ] Saved inference artifacts
- [ ] Final application
- [ ] Tests
- [ ] Final report and presentation

## Environment setup

Recommended Python version: Python 3.10+.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Initial EDA

Open the repository in VS Code and launch:

```text
notebooks/01_eda.ipynb
```

The notebook is for exploration. The final implementation will live under `src/`; the project specification does not accept a notebook-only solution.

## Main application

The shared regression data foundation is implemented without model experiments:

```powershell
.venv\Scripts\python.exe -m pytest -q --junitxml=outputs/reports/pytest_results.xml
.venv\Scripts\python.exe main.py analyze
```

The audit is written to `outputs/reports/data_preparation_audit.md`. It includes
the cleaning and feature decisions, grouped holdout/CV checks, historical random
split investigation, and remaining TA decisions. `python -m src.data.audit` also
regenerates it. The audit fits preprocessing only, with no predictive estimator.

All future regression models should reuse one preparation object:

```python
from src.data.preparation import prepare_regression_data

prepared = prepare_regression_data("config.yaml")
# prepared.X_train / y_train, X_test / y_test, groups_train / groups_test
# Reuse prepared.baseline_cv (5 folds) and prepared.tuning_cv (3 folds).
# Fit the entire preprocessing/model pipeline within each training CV fold.
```

The central configuration controls cleaning, paid-booking restriction, holdout
fraction, seed, grouped split strategy, and fold counts. Groups use normalized
flag-only allowed regression inputs before learned transformations; no ADR or
outcome fields enter the keys. AgentTop remains learned within training only.
Group overlap is zero. Rare-category pooling can still merge distinct groups into
identical encoded vectors (23 test rows with the current defaults); see the audit
before interpreting this as a stronger encoded-input separation guarantee.

Other application commands remain scaffolds for future implementation.

Planned examples:

```bash
python main.py analyze
python main.py train --task regression
python main.py tune --task regression
python main.py evaluate
python main.py cluster
python main.py predict --task regression
```

## Classification workflow and demo

From the repository root, activate the project environment and run the modular
workflow against the cleaned H2 data:

```powershell
python -m pip install -r requirements.txt
$env:H2_DATA_PATH = (Resolve-Path notebooks/data/H2_clean.csv).Path
python -m src.classification.run_all
python -m src.classification.predict examples/classification_booking.json
python -m src.classification.predict examples/classification_booking_not_canceled.json
python -m src.classification.predict examples/classification_booking.json --model "Random Forest"
python -m src.classification.predict examples/classification_booking.json --model "Stacking tuned bases"
```

The examples demonstrate both decisions with the verified default model.
The original example returns Canceled (score 0.9808). The second example
returns Not canceled (score 0.2994). Both use threshold 0.59.

The demo loads the latest completed local classification run by default.
The verified full run selected **Tuned Random Forest at 0.59** using the
validation accuracy criterion and a 65% cancellation recall floor.
To use a specific run, pass `--artifact-dir "outputs/classification_optuna_<timestamp>/models"`.
Keep the run's `model_metadata.json` next to its `models/` directory. Train from
the extracted repository with `python -m src.classification.run_all`. This
keeps the Python import paths used to save and load the stacking model consistent.
Keep all generated model and preprocessing files local. The verification used Python 3.14.2, scikit-learn 1.9.1, XGBoost 3.4.1, Optuna 5.1.0, and joblib 1.6.0.

Run the dimensionality comparison separately with:

```powershell
python -m src.classification.evaluation.dimensionality_reduction
```

The dimensionality trial compares original features, PCA, and one-component LDA
for baseline Logistic Regression. PCA is fitted inside each grouped training fold. The final
training-only refit retains 88 principal components from 109 encoded inputs
and explains 95.37% of standardized variance. See the
[PCA/LDA comparison](reports/classification_pca_lda_comparison.csv).

The [earlier notebook](notebooks/classification_optuna_grouped.ipynb) and
[its report](reports/classification.md) record the separate grouped experiment
that selected baseline Random Forest at 0.3801.

## Team contributions

Each team member should work from their own GitHub account and make meaningful incremental commits.

| Member | Responsibility | GitHub username |
|---|---|---|
| Member 1 | Data understanding & EDA | TBD |
| Member 2 | Preprocessing & feature engineering | TBD |
| Member 3 | Regression | TBD |
| Member 4 | Classification | TBD |
| Member 5 | Clustering / integration | TBD |

> Update this table after the team agrees on responsibilities.

## Important project rules

- Use H2.csv (City Hotel) for the required experiments.
- Do not merge H1 and H2 for the main experiments.
- Do not submit a notebook-only solution.
- Evaluate at least three models/algorithms for each required task.
- Compare baseline/untuned and tuned/optimized versions.
- Do not assume every dataset column is safe to use as a predictor.
- Audit for direct and indirect data leakage.
- Keep preprocessing and inference reproducible.
- Do not hard-code predictions.
- Keep meaningful Git commits throughout development.

## References

Hotel Booking Demand dataset:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

Required H2 CSV mirror:
https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
