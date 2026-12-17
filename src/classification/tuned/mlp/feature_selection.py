"""MLP: permutation importance -> manual sets -> 5-fold CV -> Optuna. Threshold is always 0.5.

Run from the repository root:
    python -m src.classification.tuned.mlp.feature_selection [importance|manual|tune|final|all]
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, optuna
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

from src.classification.baseline.mlp.model import make_model
from src.classification.preprocessing.preprocessing import build_pipeline, get_data
from src.classification.utils import metric_row

warnings.filterwarnings("ignore")
OUT = Path("outputs/reports/classification/mlp_feature_selection"); OUT.mkdir(parents=True, exist_ok=True)
EXTRA = ["ADR", "TotalOfSpecialRequests", "Agent", "Company"]  # capture time unverified
TRACKS = ("primary", "extended")
N_TRIALS = 40
MAX_GAP = 0.0095  # Train F1 - CV F1, safety margin under 1%
KEYS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]

def setup():
    d = get_data()
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                  .split(d.X_train, d.y_train, d.groups_train))
    frames = {}
    for t in TRACKS:
        cols = d.primary_cols + (EXTRA if t == "extended" else [])
        frames[t] = [f[cols].copy() for f in (d.X_train_all, d.X_val_all, d.X_test_all)]
        for f in frames[t]:
            for c in ("Agent", "Company"):
                if c in f:
                    f[c] = f[c].astype(object).where(f[c].notna(), "none").astype(str)
    return d, splits, frames

def fit(model, X, y, pos_weight=1.0):
    pipe = build_pipeline(model, X, scale_encoded=True)
    w = np.where(y == 1, pos_weight, 1.0)
    return pipe.fit(X, y, model__sample_weight=w)

def cv(X, y, splits, make, cols_per_fold, pos_weight=1.0, trial=None):
    rows, train_f1 = [], []
    for i, ((tr, va), cols) in enumerate(zip(splits, cols_per_fold)):
        p = fit(make(), X.iloc[tr][cols], y.iloc[tr], pos_weight)
        rows.append(metric_row(y.iloc[va], p.predict_proba(X.iloc[va][cols])[:, 1]))
        train_f1.append(metric_row(y.iloc[tr], p.predict_proba(X.iloc[tr][cols])[:, 1])["F1"])
        if trial:
            trial.report(float(np.mean([r["F1"] for r in rows])), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    m = {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
    m["Train_F1"] = float(np.mean(train_f1))
    m["Gap"] = m["Train_F1"] - m["F1"]
    return m

def importance():
    """Per-fold rankings, computed on a holdout inside each training fold only."""
    d, splits, frames = setup()
    for t in TRACKS:
        X, y = frames[t][0], d.y_train
        table = {}
        for i, (tr, _) in enumerate(splits):
            inner_tr, inner_va = next(StratifiedGroupKFold(5, shuffle=True, random_state=i)
                                      .split(X.iloc[tr], y.iloc[tr], d.groups_train[tr]))
            a, b = tr[inner_tr], tr[inner_va]
            p = fit(make_model(), X.iloc[a], y.iloc[a], 2.0)
            r = permutation_importance(p, X.iloc[b], y.iloc[b], scoring="f1",
                                       n_repeats=3, random_state=42)
            table[f"fold{i}"] = pd.Series(r.importances_mean, index=X.columns)
        table = pd.DataFrame(table)
        table["mean"] = table.mean(axis=1)
        table.sort_values("mean", ascending=False).to_csv(OUT / f"importance_{t}.csv")
        print(t, "\n", table["mean"].sort_values(ascending=False).round(4).to_string())

def ranking(t):
    return pd.read_csv(OUT / f"importance_{t}.csv", index_col=0)

def manual(tracks=TRACKS):
    d, splits, frames = setup()
    path = OUT / "manual_sets_cv.csv"
    rows = pd.read_csv(path).query("track not in @tracks").to_dict("records") if path.exists() else []
    for t in tracks:
        X, y, mean = frames[t][0], d.y_train, ranking(t)["mean"].sort_values(ascending=False)
        sets = {"all": list(X.columns), "positive": list(mean[mean > 0].index),
                "above_0.003": list(mean[mean > 0.003].index), "top_10": list(mean.index[:10])}
        for name, cols in sets.items():
            for label, w in [("baseline", 1.0)]:
                m = cv(X, y, splits, make_model, [cols] * 5, w)
                rows.append({"track": t, "set": name, "n": len(cols), **m, "features": "|".join(cols)})
                print(t, name, len(cols), {k: round(v, 4) for k, v in m.items()}, flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)

def make_from(params):
    shape = tuple(int(v) for v in params["shape"].split("_"))
    return MLPClassifier(hidden_layer_sizes=shape, alpha=params["alpha"],
                         batch_size=params["batch_size"], learning_rate_init=params["lr"],
                         early_stopping=True, n_iter_no_change=10, max_iter=100, random_state=42)

def fold_columns(t, cutoff, columns):
    r = ranking(t)
    return [[c for c in columns if r.loc[c, f"fold{i}"] >= cutoff] for i in range(5)]

def tune(t):
    d, splits, frames = setup()
    X, y = frames[t][0], d.y_train
    def objective(trial):
        p = {"shape": trial.suggest_categorical("shape", ["4", "8", "16", "32", "64"]),
             "alpha": trial.suggest_float("alpha", 1e-3, 3.0, log=True),
             "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
             "lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True)}
        w = trial.suggest_float("pos_weight", 1.2, 3.5)
        cutoff = trial.suggest_float("importance_threshold", -0.002, 0.004)
        m = cv(X, y, splits, lambda: make_from(p), fold_columns(t, cutoff, X.columns), w)
        trial.set_user_attr("metrics", m)
        print(t, trial.number, round(m["F1"], 4), flush=True)
        # Any trial over the gap limit ranks below every trial within it.
        return m["F1"] if m["Gap"] <= MAX_GAP else -m["Gap"]
    study = optuna.create_study(
        study_name=f"{t}_gap", storage=f"sqlite:///{OUT}/optuna.db", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    if not study.trials:
        study.enqueue_trial({"shape": "16", "alpha": 0.1, "batch_size": 128, "lr": 0.001,
                             "pos_weight": 2.0, "importance_threshold": -0.002})
    study.optimize(objective, n_trials=max(0, N_TRIALS - len(study.trials)))
    print(t, "trials", len(study.trials), "best", study.best_value, study.best_params)

def evaluate(label, t, cols, models, pos_weight, frames, d):
    Xtr, Xva, Xte = [f[cols] for f in frames[t]]
    pipes = [fit(m, Xtr, d.y_train, pos_weight) for m in models]
    keys = KEYS + ["Balanced_Accuracy", "Brier", "Confusion_Matrix_TN_FP_FN_TP"]
    out = []
    for split, X, y in [("train", Xtr, d.y_train), ("validation", Xva, d.y_val),
                        ("test", Xte, d.y_test)]:
        prob = np.mean([p.predict_proba(X)[:, 1] for p in pipes], axis=0)
        m = metric_row(y, prob, 0.5)
        if split == "train":
            train_f1 = m["F1"]
        out.append({"track": t, "model": label, "split": split, "n_features": len(cols),
                    **{k: m[k] for k in keys}, "Train_F1_gap": train_f1 - m["F1"]})
    return out

def final():
    d, splits, frames = setup()
    manual_cv = pd.read_csv(OUT / "manual_sets_cv.csv")
    rows, chosen = [], {}
    for t in TRACKS:
        allc = list(frames[t][0].columns)
        sel = manual_cv[manual_cv.track == t].sort_values("F1", ascending=False).iloc[0]
        rows += evaluate("baseline_all", t, allc, [make_model()], 1.0, frames, d)
        rows += evaluate(f"baseline_selected ({sel['set']})", t, sel.features.split("|"),
                         [make_model()], 1.0, frames, d)
        mean = ranking(t)["mean"]
        study = optuna.load_study(study_name=f"{t}_gap", storage=f"sqlite:///{OUT}/optuna.db")
        p, scores = study.best_params, study.best_trial.user_attrs["metrics"]
        if study.best_value < 0:
            print(f"WARNING: no {t} trial met the gap limit; increase N_TRIALS.")
        cols = [c for c in allc if mean[c] >= p["importance_threshold"]]
        ensemble = [make_from(p).set_params(random_state=s) for s in range(42, 47)]
        rows += evaluate("tuned_ensemble5", t, cols, ensemble, p["pos_weight"], frames, d)
        chosen[t] = {"params": p, "cv": scores, "features": cols,
                     "dropped": [c for c in allc if c not in cols]}
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validation_test_metrics.csv", index=False)
    (OUT / "best.json").write_text(json.dumps(chosen, indent=2))
    print(res.round(4).to_string(index=False)); print(json.dumps(chosen))

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("importance", "all"): importance()
    if stage in ("manual", "all"): manual(sys.argv[2:] or TRACKS)
    if stage in ("tune", "all"):
        for t in (sys.argv[2:] or TRACKS): tune(t)
    if stage in ("final", "all"): final()