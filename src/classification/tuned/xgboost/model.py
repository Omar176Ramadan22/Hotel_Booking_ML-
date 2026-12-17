"""Optuna-tuned XGBoost."""

from ...baseline.xgboost.model import NAME, SCALE_ENCODED, make_model
from ...config import MIN_CANCEL_RECALL, N_TRIALS, DECISION_THRESHOLD, get_output_dir
from ...preprocessing.preprocessing import build_pipeline, get_data
from ...utils import metric_row
import pandas as pd
from matplotlib.figure import Figure
from ..common import report, run_search


def suggest_parameters(trial):
    return {
        "model__gamma": trial.suggest_float("gamma", 0.0, 3.0),
        "model__scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 2.4),
        "model__n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 300]),
        "model__max_depth": trial.suggest_int("max_depth", 2, 6),
        "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "model__min_child_weight": trial.suggest_categorical("min_child_weight", [1, 3, 5, 10]),
        "model__subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "model__reg_lambda": trial.suggest_categorical("reg_lambda", [1.0, 5.0, 10.0]),
        "model__reg_alpha": trial.suggest_categorical("reg_alpha", [0.0, 0.1, 1.0]),
    }


def importance_table(pipeline, columns):
    """Sum normalized XGBoost gain shares across each original column's encoded levels."""
    names = pipeline[:-1].get_feature_names_out()
    def source(name):
        label = name.split("__", 1)[-1]
        return max((c for c in columns if label == c or label.startswith(c + "_")), key=len)

    table = pd.DataFrame({"encoded": names, "feature": [source(n) for n in names],
                          "gain_share": pipeline[-1].feature_importances_})
    grouped = table.groupby("feature").gain_share.sum().reindex(columns, fill_value=0)
    return table, grouped


def baseline_importance(x, y):
    baseline = build_pipeline(make_model(), x, scale_encoded=SCALE_ENCODED)
    baseline.fit(x, y)
    return importance_table(baseline, x.columns)[1]


def save_plots(result):
    output = get_output_dir()
    selected = result["cv_row"]["Selected_Features"]
    encoded, tuned = importance_table(result["model"], selected)
    comparison = pd.DataFrame({"Baseline": result["baseline_importance"], "Tuned": tuned})
    comparison["Selected"] = comparison.index.isin(selected)
    comparison.sort_values("Baseline", ascending=False).to_csv(output / "xgb_features.csv", index_label="feature")
    top = encoded.nlargest(15, "gain_share").sort_values("gain_share")
    top.to_csv(output / "xgb_top_encoded.csv", index=False)
    fig = Figure(figsize=(10, 8), layout="constrained")
    ax = fig.subplots()
    comparison.sort_values("Baseline")[["Baseline", "Tuned"]].plot.barh(
        ax=ax, color=["#8796a7", "#087e83"], width=.8)
    ax.set(title="XGBoost feature importance", xlabel="Sum of normalized gain shares", ylabel="")
    fig.savefig(output / "xgb_features.png", dpi=150)
    fig = Figure(figsize=(9, 6), layout="constrained")
    ax = fig.subplots()
    ax.barh(top.encoded.str.split("__", n=1).str[-1], top.gain_share, color="#087e83")
    ax.set(title="Tuned XGBoost | Top encoded features", xlabel="Normalized gain")
    fig.savefig(output / "xgb_top_encoded.png", dpi=150)


def score_fold(train, valid):
    metrics = ("Accuracy", "Balanced_Accuracy", "F1", "Precision", "Recall", "ROC_AUC", "PR_AUC")
    average = sum(valid[key] for key in metrics) / len(metrics)
    gap = sum(max(0, train[key] - valid[key]) for key in ("Accuracy", "F1"))
    shortfall = max(0, MIN_CANCEL_RECALL - valid["Recall"])
    imbalance = abs(valid["Precision"] - valid["Recall"])
    return average - gap - shortfall - 0.2 * imbalance


def train():
    result = run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters,
                        importance_fn=baseline_importance, score_fold=score_fold,
                        n_trials=max(20, N_TRIALS))
    save_plots(result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Also evaluate the locked model on test")
    args = parser.parse_args()
    result = train()
    report(result)
    data = get_data()
    splits = {"Train": (data.X_train_primary, data.y_train),
              "Validation": (data.X_val_primary, data.y_val)}
    if args.test:
        splits["Test"] = (data.X_test_primary, data.y_test)
    table = pd.DataFrame({
        split: metric_row(y, result["model"].predict_proba(x)[:, 1], DECISION_THRESHOLD)
        for split, (x, y) in splits.items()
    })
    print(table.to_string())
    table.to_csv(get_output_dir() / "xgb_metrics.csv")
    print("Results:", get_output_dir())
