"""Train the eight requested single-model candidates and one stacked candidate."""

import pandas as pd

from ..baseline_models.logistic_regression import train as baseline_lr
from ..baseline_models.random_forest import train as baseline_rf
from ..baseline_models.xgboost_model import train as baseline_xgb
from ..baseline_models.mlp import train as baseline_mlp
from ..config import RUN_MLP, RUN_OPTUNA_SEARCH, RUN_STACKING, get_output_dir
from ..tuned.logistic_regression_tuned import train as tuned_lr
from ..tuned.random_forest_tuned import train as tuned_rf
from ..tuned.xgboost_tuned import train as tuned_xgb
from ..tuned.mlp_tuned import train as tuned_mlp
from ..tuned.stacking_tuned import train as tuned_stacking
from ..utils import display


def train_candidates():
    baseline_functions = [baseline_lr, baseline_rf, baseline_xgb]
    tuned_functions = [tuned_lr, tuned_rf, tuned_xgb]
    if RUN_MLP:
        baseline_functions.append(baseline_mlp)
        tuned_functions.append(tuned_mlp)

    baseline = [function() for function in baseline_functions]
    tuned = [function() for function in tuned_functions] if RUN_OPTUNA_SEARCH else []
    results = baseline + tuned
    if RUN_STACKING and RUN_MLP and RUN_OPTUNA_SEARCH:
        results.append(tuned_stacking({result["name"]: result for result in tuned}))

    baseline_table = pd.DataFrame([item["cv_row"] for item in baseline])
    baseline_table.to_csv(get_output_dir() / "baseline_cv_comparison.csv", index=False)
    pd.DataFrame([item["val_row"] for item in results]).to_csv(
        get_output_dir() / "validation_at_050.csv", index=False
    )
    print("Baseline models (3-fold grouped CV):")
    display(baseline_table.round(4))
    if tuned:
        tuned_table = pd.DataFrame([item["cv_row"] for item in tuned])
        tuned_table.to_csv(get_output_dir() / "tuned_cv_comparison.csv", index=False)
        print("Optuna tuned models (3-fold grouped CV):")
        display(tuned_table.round(4))
    return results
