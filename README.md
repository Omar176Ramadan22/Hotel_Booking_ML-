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
pip install -r requirements.txt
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
python main.py train --task classification
python main.py tune --task regression
python main.py evaluate
python main.py cluster
python main.py predict --task regression
python main.py predict --task classification
```

## Classification demo

Run these commands from the repository root in PowerShell. The saved pipeline was verified with Python 3.14.2, scikit-learn 1.9.1, and joblib 1.6.0.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt scikit-learn==1.9.1 joblib==1.6.0
.\.venv\Scripts\python.exe main.py predict --task classification --booking examples/classification_booking.json
```

Place the live-demo files `classification_pipeline.joblib` and `classification_metadata.json` in `artifacts/classification_optuna/`. The submission archive excludes the trained pipeline. An alternate artifact directory can be passed with `--model-dir`.

The example returns `prediction: 1` (Canceled), a cancellation score near `0.7375`, and a decision threshold of `0.3801`. The CLI computes `total_guests` from the raw booking fields.

To reproduce the model, install the additional notebook dependencies with `.\.venv\Scripts\python.exe -m pip install optuna==5.1.0 xgboost==3.4.1`. Open [the classification notebook](notebooks/classification_optuna_grouped.ipynb) with that environment and run it from the repository or its `notebooks/` folder. It reads `notebooks/data/H2_clean.csv` and writes a new timestamped directory under the kernel's working directory in `outputs/`. Pass its `artifacts/` directory to the prediction command with `--model-dir` to use the rebuilt model. Set `HOTEL_BOOKING_CLEAN_CSV` if your source CSV is in another location.

The notebook defaults to the full experiments. For a shorter notebook check, set `RUN_PCA_LDA = False` and `RUN_TEMPORAL_CHECK = False` in the setup cell. The CLI demo uses the saved model. The full run reuses the Original baseline fits in the dimensionality comparison.

See the [classification report](reports/classification.md) and [Optuna trial results](reports/classification_optuna_trials.csv).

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
