"""Run settings and paths for the modular classification project."""

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

RANDOM_STATE = 42
TARGET = "IsCanceled"
N_SPLITS = 3
N_TRIALS = 6
MIN_CANCEL_RECALL = 0.65
DECISION_THRESHOLD = 0.50
MIN_GROUP_SIZE = 30
RUN_OPTUNA_SEARCH = True
RUN_MLP = True
RUN_STACKING = True
RUN_PCA_LDA = True
RUN_PERMUTATION_IMPORTANCE = True
RUN_TEMPORAL_CHECK = True
PREVIOUSLY_EVALUATED_TEST_SET = True
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_CANDIDATES = [
    "notebooks/data/H2_clean.csv",  # all models read the same cleaned dataset
]
# Cleaned CSV used by the original Logistic Regression and Random Forest work.
CLEAN_DATA_PATH = PROJECT_ROOT / "notebooks" / "data" / "H2_clean.csv"


def find_data_path():
    override = os.environ.get("H2_DATA_PATH")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"H2_DATA_PATH does not exist: {path}")
        return path

    for relative in DATA_CANDIDATES:
        path = PROJECT_ROOT / relative
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Data file not found. Put H2_clean.csv under notebooks/data/ or set H2_DATA_PATH to your CSV."
    )


@lru_cache(maxsize=1)
def get_output_dir():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = PROJECT_ROOT / "outputs" / f"classification_optuna_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "models").mkdir()
    print("Run outputs:", output_dir.resolve())
    return output_dir