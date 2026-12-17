"""Train the five final models and save them as self-contained joblib pipelines.

    python -m src.classification.train                  # all five
    python -m src.classification.train xgboost mlp      # a subset
"""
import argparse
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .config import PROJECT_ROOT
from .preprocessing.inference import BookingInput
from .preprocessing.preprocessing import get_data
from .tuned.logistic_regression import model as logistic
from .tuned.mlp import model as mlp
from .tuned.random_forest import model as forest
from .tuned.stacking import model as stacking
from .tuned.xgboost import model as xgboost

MODELS = ["xgboost", "mlp", "stacking", "random_forest", "logistic_regression"]


def with_input_layer(model, X):
    pipeline = Pipeline([("input", BookingInput(list(X.columns)).fit(X)), ("model", model)])
    return pipeline


def save(name, model, X, folder):
    path = folder / f"{name}_model.joblib"
    joblib.dump(with_input_layer(model, X), path, compress=3)
    print(f"Saved {path}  ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help=f"any of: {', '.join(MODELS)} (default: all)")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    args = parser.parse_args()
    wanted = args.models or MODELS
    unknown = set(wanted) - set(MODELS)
    if unknown:
        parser.error(f"unknown models: {', '.join(sorted(unknown))}")
    args.output.mkdir(parents=True, exist_ok=True)

    tuned = {}
    for name, module in (("xgboost", xgboost), ("mlp", mlp)):
        if name in wanted or "stacking" in wanted:
            result = module.train()
            tuned[result["name"]] = result
            if name in wanted:
                save(name, result["model"], get_data().X_train_primary, args.output)
    if "stacking" in wanted:
        save("stacking", stacking.train(tuned)["model"],
             stacking.stacking_inputs(get_data())[0], args.output)
    if "random_forest" in wanted:
        pipeline, X, _ = forest.train()
        pipeline.set_params(model__n_jobs=1)  # fit is unchanged; predict single-threaded in a GUI
        save("random_forest", pipeline, X, args.output)
    if "logistic_regression" in wanted:
        pipeline, X, _ = logistic.train()
        save("logistic_regression", pipeline, X, args.output)


if __name__ == "__main__":
    main()
