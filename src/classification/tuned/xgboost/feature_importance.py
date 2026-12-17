from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.classification.baseline.xgboost.model import make_model
from src.classification.preprocessing.preprocessing import build_pipeline, get_data

# Change these settings here only.
THRESHOLD = 0.50
DROP_FEATURES = ["ArrivalDateDayOfMonth", "Adults", "Children", "Babies"]


# Best completed Optuna trial by CV F1 (trial 3).
TUNED_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.0835361075531176,
    "min_child_weight": 10,
    "subsample": 0.8166031869068446,
    "colsample_bytree": 0.7814047095321688,
    "reg_lambda": 1.0,
    "reg_alpha": 1.0,
}


def evaluate(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": metrics.accuracy_score(y, pred),
        "F1": metrics.f1_score(y, pred, zero_division=0),
        "Precision": metrics.precision_score(y, pred, zero_division=0),
        "Recall": metrics.recall_score(y, pred, zero_division=0),
        "Balanced accuracy": metrics.balanced_accuracy_score(y, pred),
        "ROC AUC": metrics.roc_auc_score(y, prob),
        "Average precision": metrics.average_precision_score(y, prob),
        "Brier": metrics.brier_score_loss(y, prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def plot_importance(values, title, color, filename):
    print(title)
    print(values.sort_values(ascending=False).to_string())
    values.sort_values().plot.barh(figsize=(8, 6), color=color, title=title)
    plt.xlabel("Feature importance")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def main():
    if not 0 <= THRESHOLD <= 1:
        raise ValueError("THRESHOLD must be between 0 and 1")
    data = get_data()
    train = data.X_train_primary.drop(columns=DROP_FEATURES)
    val = data.X_val_primary.drop(columns=DROP_FEATURES)
    test = data.X_test_primary.drop(columns=DROP_FEATURES)
    model = build_pipeline(make_model().set_params(**TUNED_PARAMS), train)
    print("Threshold:", THRESHOLD, "Dropped:", DROP_FEATURES)

    # Use the same threshold in all five folds.
    start = perf_counter()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_validate(model, train, data.y_train, cv=folds, scoring=evaluate,
                        return_train_score=True, error_score="raise")
    for metric in ["Accuracy", "F1", "Precision", "Recall", "ROC AUC", "Average precision"]:
        scores = cv["test_" + metric]
        print(f"CV {metric}: {scores.mean():.4f} +/- {scores.std():.4f}")
    train_f1 = cv["train_F1"].mean()
    print(f"Train F1 mean: {train_f1:.4f}, gap: {train_f1 - cv['test_F1'].mean():.4f}")
    print(f"CV time: {perf_counter() - start:.1f}s")

    # Fit once and compare all three splits.
    model.fit(train, data.y_train)
    results = pd.DataFrame({
        "Train": evaluate(model, train, data.y_train),
        "Validation": evaluate(model, val, data.y_val),
        "Test": evaluate(model, test, data.y_test),
    })
    print(results.round(4).to_string())

    # Match each encoded name to its longest original column prefix.
    names = [n.split("__")[-1] for n in model[:-1].get_feature_names_out()]
    importance = pd.Series(model[-1].feature_importances_, index=names)

    def original_column(name):
        matches = [c for c in train.columns if name == c or name.startswith(c + "_")]
        return max(matches, key=len, default=name)

    grouped = importance.groupby(original_column).sum()
    plot_importance(importance.nlargest(15), "Tuned XGBoost - top 15 encoded features",
                    "#3b6ea5", "tuned_xgb_importance_encoded.png")
    plot_importance(grouped, "Tuned XGBoost - importance per original feature",
                    "#d9822b", "tuned_xgb_importance_by_feature.png")


if __name__ == "__main__":
    main()
