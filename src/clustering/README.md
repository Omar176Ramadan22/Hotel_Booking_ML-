# Hotel Booking Clustering

## Bel Franco

- `data.py`: by2ra el raw data, by3mel cleaning w feature engineering, w byegahhez 4 representations.
- `models.py`: feeh K-Means, GMM w Agglomerative.
- `evaluation.py`: by7seb metrics, by2aren el results w by5tar a7san configuration.
- `experiments.py`: byeshaghel baseline, tuning w final selected models.
- `inference.py`: by7amel el models el محفوظة w byetla3 prediction lel GUI.

## Active files and responsibilities

| File | Responsibility |
|---|---|
| `data.py` | Loads the original H2 CSV through the shared cleaning function, creates booking features, makes the shared train/validation/test split, and prepares all four feature representations. |
| `models.py` | Defines K-Means, GMM and Agglomerative baseline models, hyperparameter searches, selected-model fitting and prediction methods. |
| `evaluation.py` | Calculates clustering metrics, collects experiment result tables, ranks candidate configurations using Silhouette, Davies-Bouldin and Calinski-Harabasz, and builds cluster profiles. |
| `experiments.py` | Single experiment entry point for baseline runs, tuning, selected-model refitting, final test reporting, plots and saving local model artifacts. |
| `inference.py` | Loads saved artifacts and applies the stored preprocessor and model to new feature rows. This is the module the shared GUI should call. |
| `__init__.py` | Marks this directory as a Python package. |

## Data workflow

`prepare_experiments()` in `data.py` reads `data/H2.csv`, calls the shared cleaner in `src/data/load.py`, creates engineered booking features, and prepares one shared 70/15/15 split. It fits each representation's preprocessor on training data only and transforms validation and test data with that fitted transformer.

The four representations are:

- `selected_4`: LeadTime, TotalNights, TotalGuests and ADR.
- `seasonal_timing`: LeadTime and cyclical booking/arrival month features.
- `customer_profile`: numerical, binary and customer/market-segment features.
- `mixed_48`: numerical, binary and categorical booking features.

Note: `selected_4` means the four-feature representation. It does not force
the clustering algorithm to produce four clusters; the selected cluster count
is saved separately in each model artifact.

## Experiment commands

Run commands from the project root.

Run baseline configurations only:

```bash
python -m src.clustering.experiments --stage baseline --model all --representation selected_4
```

Run the hyperparameter searches (each search table includes its baseline row):

```bash
python -m src.clustering.experiments --stage tune --model all --representation selected_4
```

Refit the validation-selected configurations on train + validation, evaluate them once on test, and save the model bundles:

```bash
python -m src.clustering.experiments --stage selected --model all --representation selected_4
```

Run tuning and then selected-model fitting in one command:

```bash
python -m src.clustering.experiments --stage all --model all --representation selected_4
```

To run the complete set of models on all four representations, replace `selected_4` with `all` for `--representation`. Agglomerative clustering uses a fixed representative sample, and high-dimensional representations can require more memory/time.

## Saved outputs

- Search tables and comparison reports: `outputs/tables/`.
- PCA plots and Agglomerative dendrograms: `outputs/figures/`.
- Model bundles: `outputs/models/{algorithm}_{representation}.joblib`.

Each selected model bundle contains the fitted preprocessor, fitted estimator, feature names, selected configuration, development-set cluster profiles and final test metrics. The preprocessor is part of the artifact so inference uses exactly the same transformation as training.

## Shared GUI integration

The shared GUI should import:

```python
from src.clustering.inference import predict_booking, predict_all_models
```

For `selected_4`, pass a mapping containing `LeadTime`, `TotalNights`, `TotalGuests` and `ADR`. Other representations require the feature columns listed in their saved artifact. For GMM, inference also returns component probabilities. Agglomerative prediction uses the nearest-cluster-centroid approximation because the estimator has no native prediction method for unseen rows.

The GUI should not refit preprocessing or train models itself. It should call the saved inference functions.

## Legacy files

Older clustering modules, duplicate experiment scripts and temporary helpers have been moved under `archive/`. They are retained for reference and are not part of the active workflow.
