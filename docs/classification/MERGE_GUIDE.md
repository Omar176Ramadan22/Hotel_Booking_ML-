# Classification merge guide

The main repository already owns `data/`, `notebooks/data/`, `src/data/`,
`src/regression/`, `src/clustering/`, and the root `main.py`. Classification is
added without replacing those modules.

## File mapping

| Classification file | Destination |
| --- | --- |
| classification package | `src/classification/` |
| classification inference helpers | `src/inference/classification.py`, `src/inference/gui_classification.py` |
| booking examples | `src/inference/examples/` |
| classification tests | `tests/test_classification_preprocessing.py` |
| classification reports | `outputs/reports/classification/` |
| classification figures | `outputs/figures/xgboost/` |
| changelog and notes | `docs/classification/` |

The classification code reads the main repository's `notebooks/data/H2_clean.csv`.
The cleaned file was verified to have the same normalized SHA-256 used by the
locked Logistic Regression and Random Forest results.

## Git merge steps

Create a branch from the main repository, copy the contents of
`classification_overlay_for_main.zip` into the repository root, and inspect the
diff before committing:

```powershell
git switch -c classification-integration
Expand-Archive classification_overlay_for_main.zip -DestinationPath . -Force
git diff --stat
git diff -- main.py README.md .gitignore
```

Install the existing project dependencies plus Optuna:

```powershell
pip install -r requirements-optuna.txt
```

The source workflow can be checked with:

```powershell
python -m src.classification.run_all
```

For live prediction, keep the five classification joblib files in the local
`artifacts/` directory. They are intentionally ignored by Git. Then use:

```powershell
python main.py predict --task classification --model stacking --input src/inference/examples/classification_booking.json
```

Do not commit `.joblib`, `.venv`, or local data copies.
