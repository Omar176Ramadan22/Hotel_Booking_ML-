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
MIN_GROUP_SIZE = 30
RUN_OPTUNA_SEARCH = True
RUN_MLP = True
RUN_STACKING = True
RUN_PCA_LDA = True
RUN_PERMUTATION_IMPORTANCE = True
RUN_TEMPORAL_CHECK = True
PREVIOUSLY_EVALUATED_TEST_SET = True
PROJECT_ROOT = Path.cwd() if (Path.cwd() / "config.yaml").exists() else Path(__file__).resolve().parent.parent


def find_data_path():
    override = os.environ.get("H2_DATA_PATH")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"H2_DATA_PATH does not exist: {path}")
        return path
    candidates = [
        Path("data/processed/h2_clean_all_columns.csv"),
        Path("data/H2.csv"),
        Path("data/H2_clean.csv"), Path("notebooks/data/H2_clean.csv"),
        Path("H2_clean.csv"), Path.home() / "Downloads" / "H2_clean.csv",
        PROJECT_ROOT / "data" / "processed" / "h2_clean_all_columns.csv",
        PROJECT_ROOT / "data" / "H2.csv",
        PROJECT_ROOT / "data" / "H2_clean.csv",
        PROJECT_ROOT / "notebooks" / "data" / "H2_clean.csv",
    ]
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        candidates.extend(kaggle_root.glob("**/H2_clean.csv"))
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        raise FileNotFoundError("Set H2_DATA_PATH to H2_clean.csv, or place it under data/.")
    return found


@lru_cache(maxsize=1)
def get_output_dir():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path("outputs") / f"classification_optuna_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "models").mkdir()
    print("Run outputs:", output_dir.resolve())
    return output_dir
