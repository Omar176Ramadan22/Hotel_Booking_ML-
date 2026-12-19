"""Compare original features and PCA for Logistic Regression."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# clone: bey3mel copy gedida unfitted men el estimator/pipeline b nafs el parameters.
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import StandardScaler

from ..baseline.common import SCORING
# load_lock imported bas mesh mosta5dam hena; el comparison mesh el final tuned model.
from ..tuned.logistic_regression.model import load_lock
from ..config import get_output_dir
from ..preprocessing.preprocessing import build_pipeline, get_data
from ..utils import display, metric_row


# El hadaf ne2aren 3 representations le nafs Logistic Regression: Original, PCA, LDA.
# Dimensionality reduction = ne7awel columns kteer le components a2al; mesh feature selection.
def run_dimensionality_reduction():
    # Bengeeb el prepared data wel splits elly already mawgoda.
    data = get_data()
    # X = training features, y = IsCanceled (0/1). El validation lel evaluation bas.
    X, y = data.X_train_primary, data.y_train
    output_dir = get_output_dir()
    # PCA = unsupervised: mesh beyesta5dem y 3ashan yet3allem el components.
    # Beyla2y directions fe el data feha a3la variance; kol component linear combination men el features.
    pca_steps = [
        # Scaling: (x - mean) / std. 3ashan el columns elly scale beta3ha kbeer matekontrolsh el PCA.
        # Mean w std yet3alemo men training bas gowwa el pipeline.
        ("encoded_scaler", StandardScaler()),
        # 0.95 = retain at least 95% men el total variance, mesh 95% men el columns aw accuracy.
        # Law 0.99 components momken tezid; law 0.80 momken te2el w ne5sar information.
        # svd_solver="full": full SVD 3ashan ne7seb el principal components w ne5tar 3adadhom.
        ("pca", PCA(n_components=0.95, svd_solver="full")),
    ]
    # LDA = supervised: beyesta5dem X w y 3ashan yefsel el classes.
    # Bey7awel yekabar el between-class separation relative lel within-class variation.
    lda_steps = [
        # Scaling: (x - mean) / std. 3ashan el columns elly scale beta3ha kbeer matekontrolsh el PCA.
        # Mean w std yet3alemo men training bas gowwa el pipeline.
        ("encoded_scaler", StandardScaler()),
        # n_components=1: 3andena 2 classes fa max components = classes-1 = 1 (law features kefaia).
        # LDA hena transformer mesh el final classifier; LR howa elly bey3mel el prediction.
        ("lda", LinearDiscriminantAnalysis(n_components=1)),
    ]
    rows = []
    # Original = preprocessing el 3ady men 8eir reduction, mesh raw data.
    # Nafs LR settings w nafs splits 3ashan ne2aren effect of representation.
    experiments = {"Original": [], "PCA": pca_steps, "LDA": lda_steps}
    for representation, steps in experiments.items():
        # Pipeline: preprocessing -> optional PCA/LDA -> Logistic Regression.
        # El transforms betetfit gowwa kol training fold 3ashan mane3 el data leakage.
        pipeline = build_pipeline(
            # C inverse regularization strength: C a2al = regularization a2wa.
            # L2 bey2alel magnitude el weights; lbfgs optimizer bey7awel ye2alel el loss.
            # l1_ratio=0.0 mesh byed5al L1 penalty hena; max_iter=3000 upper limit lel optimization.
            # El settings de fixed reference settings, mesh final Logs + Splines/class-weighted LR.
            LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", l1_ratio=0.0,
                               max_iter=3000, random_state=42),
            # scale_encoded=True lel Original bas; PCA/LDA 3andhom StandardScaler explicit.
            # Da 3ashan mane3 scaling el encoded data twice b nafs el purpose.
            X, extra_steps=steps, scale_encoded=not steps,
        )
        # cross_validate byefit fresh pipeline fe kol fold w ye7seb el held-out scores.
        # cv=data.cv_splits: nafs el grouped folds. scoring=SCORING: el metrics elly e5tarnaha.
        # n_jobs=1: sequential execution; error_score="raise": ay fit error yeb2a wad7.
        scores = cross_validate(
            pipeline, X, y, cv=data.cv_splits, scoring=SCORING,
            n_jobs=1, error_score="raise",
        )
        # Ba3d CV, fit gedid 3ala kol training data 3ashan ne2ayem 3ala external validation.
        # clone mesh ben3eed est5dam model fitted 3ala fold wa7ed.
        fitted = clone(pipeline).fit(X, y)
        # predict_proba byetla3 probability lel classes; [:,1] probability of cancellation
        # assuming class order [0,1]. Mesh hard prediction 0/1.
        probability = fitted.predict_proba(data.X_val_primary)[:, 1]
        row = {"Model": "Logistic Regression", "Representation": representation}
        # scores["test_..."] hena scores of held-out CV folds, mesh el independent H2 test.
        # Mean = average el metric 3abr el folds.
        for metric in SCORING:
            row[f"CV_{metric.upper()}_Mean"] = float(np.mean(scores[f"test_{metric}"]))
        # metric_row bey7seb validation metrics. El threshold mesh explicit hena;
        # el code bey3tamed 3ala default el function (mafrood 0.50 fel project).
        # ROC-AUC/PR-AUC ranking metrics; F1/precision/recall depend on el decision threshold.
        row.update({f"Validation_{key}": value
                    for key, value in metric_row(data.y_val, probability).items()})
        if representation == "PCA":
            # n_features_in_ = 3adad el columns elly waslet lel PCA after encoding.
            # n_components_ = 3adad el components elly PCA e7tafez beeha.
            # sum(explained_variance_ratio_) = total retained variance, mesh classification accuracy.
            pca = fitted.named_steps["pca"]
            row.update(
                Encoded_Features=pca.n_features_in_,
                Retained_Components=pca.n_components_,
                Explained_Variance=float(pca.explained_variance_ratio_.sum()),
            )
        elif representation == "LDA":
            row["Retained_Components"] = 1
        # Ben7afez fitted[:-1]: preprocessing + reduction bas, men 8eir LR elly a5er step.
        # El joblib da transformer artifact mesh complete prediction model.
        if steps:
            slug = "logistic_regression"
            joblib.dump(fitted[:-1], output_dir / f"{slug}_{representation.lower()}_preprocessing.joblib")
        rows.append(row)

    # Ben7afez comparison table fe CSV (Original/PCA/LDA), mesh ben3mel Optuna.
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "pca_lda_comparison.csv", index=False)

    # Visual evidence for the report: keep the comparison at the same fixed
    # threshold used by the evaluation table.
    # El graph da bey2aren F1 w PR-AUC lel grouped CV wel external validation side by side.
    # F1 = harmonic mean between precision and recall; PR-AUC = area under precision-recall curve.
    # El bar difference mesh train-validation gap, 3ashan el CV scores already held-out.
    order = ["Original", "PCA", "LDA"]
    chart = table.set_index("Representation").loc[order].reset_index()
    x = np.arange(len(chart))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    axes[0].bar(x - width / 2, chart["CV_F1_Mean"], width, label="Grouped CV F1")
    axes[0].bar(x + width / 2, chart["Validation_F1"], width, label="Validation F1")
    axes[0].set_title("Logistic Regression: F1 comparison")
    axes[0].set_ylabel("F1")
    axes[0].set_xticks(x, order)
    axes[0].set_ylim(0, max(chart[["CV_F1_Mean", "Validation_F1"]].max()) * 1.25)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].bar(x - width / 2, chart["CV_PR_AUC_Mean"], width, label="Grouped CV PR-AUC")
    axes[1].bar(x + width / 2, chart["Validation_PR_AUC"], width, label="Validation PR-AUC")
    axes[1].set_title("PR-AUC comparison")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_xticks(x, order)
    axes[1].set_ylim(0, max(chart[["CV_PR_AUC_Mean", "Validation_PR_AUC"]].max()) * 1.18)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    for axis in axes:
        for container in axis.containers:
            axis.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    fig.suptitle("PCA/LDA representation comparison", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_lda_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # PCA keeps a 95% variance target; LDA keeps one discriminant component.
    # Original np.nan means not applicable: mafish reduced components, mesh zero columns.
    # PCA variance compared to 95% target; LDA one component, variance mesh comparable.
    components = [
        ("Original", np.nan, np.nan),
        ("PCA", float(chart.loc[chart["Representation"] == "PCA", "Retained_Components"].iloc[0]),
         float(chart.loc[chart["Representation"] == "PCA", "Explained_Variance"].iloc[0])),
        ("LDA", float(chart.loc[chart["Representation"] == "LDA", "Retained_Components"].iloc[0]), np.nan),
    ]
    comp_frame = pd.DataFrame(components, columns=["Representation", "Retained_Components", "Explained_Variance"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(comp_frame["Representation"], comp_frame["Retained_Components"], color=["#9bbbd4", "#165a88", "#4f8a68"])
    axes[0].set_title("Retained components")
    axes[0].set_ylabel("Components")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(["PCA"], [comp_frame.loc[comp_frame["Representation"] == "PCA", "Explained_Variance"].iloc[0]], color="#165a88")
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1, label="95% target")
    axes[1].set_title("PCA explained variance")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Explained variance")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Representation size and PCA variance", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_lda_components.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Fold-wise PCA variance curves, matching the visual evidence style used
    # in the other model reports. LDA has discriminant components rather than
    # an explained-variance spectrum, so it remains in the comparison bars.
    # Hena ben3mel PCA per fold 3ashan nersom el explained variance curve without leakage.
    fold_curves = []
    for fold_number, (fit_idx, _) in enumerate(data.cv_splits, start=1):
        # Benesta5dem training indices bas; held-out data mesh beted5ol fit.
        X_fit = X.iloc[fit_idx]
        y_fit = y.iloc[fit_idx]
        fold_pipeline = build_pipeline(
            LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                               l1_ratio=0.0, max_iter=3000, random_state=42),
            X_fit,
            extra_steps=[
                ("encoded_scaler", StandardScaler()),
                # Hena n_components mesh specified: retain all available components 3ashan nersom full curve.
                # Mesh el PCA 95% experiment tany, da visualization lel component selection.
                ("pca", PCA(svd_solver="full")),
            ],
        )
        # Fit on X_fit only; y_fit lel LR, PCA mesh beyesta5dem y.
        fold_pipeline.fit(X_fit, y_fit)
        explained = fold_pipeline.named_steps["pca"].explained_variance_ratio_
        # cumsum = cumulative sum: e.g. variance [0.5,0.3,0.15] -> [0.5,0.8,0.95].
        # Awal component count yewsal lel 0.95 howa target count for that fold.
        fold_curves.append((fold_number, np.cumsum(explained)))

    # El combined graph: variance curve, F1, PR-AUC, number of retained components.
    # Law PCA/LDA scores a2al, momken reduction shal information mofeeda lel target.
    # PCA maximizes variance mesh separation; LDA separation bas one direction may lose detail.
    evidence_fig, evidence_axes = plt.subplots(2, 2, figsize=(12, 8.5))
    variance_axis = evidence_axes[0, 0]
    for fold_number, cumulative in fold_curves:
        components = np.arange(1, len(cumulative) + 1)
        variance_axis.plot(components, cumulative, linewidth=1.8, label=f"Fold {fold_number}")
    variance_axis.axhline(0.95, color="black", linestyle="--", linewidth=1.2, label="95% threshold")
    variance_axis.set_title("PCA cumulative explained variance")
    variance_axis.set_xlabel("Retained principal components")
    variance_axis.set_ylabel("Cumulative explained variance")
    variance_axis.set_ylim(0, 1.02)
    variance_axis.grid(alpha=0.25)
    variance_axis.legend(fontsize=8)

    f1_axis = evidence_axes[0, 1]
    f1_axis.bar(x - width / 2, chart["CV_F1_Mean"], width, label="Grouped CV F1")
    f1_axis.bar(x + width / 2, chart["Validation_F1"], width, label="Validation F1")
    f1_axis.set_title("F1 comparison")
    f1_axis.set_xticks(x, order)
    f1_axis.set_ylim(0, max(chart[["CV_F1_Mean", "Validation_F1"]].max()) * 1.25)
    f1_axis.grid(axis="y", alpha=0.25)
    f1_axis.legend(fontsize=8)

    pr_axis = evidence_axes[1, 0]
    pr_axis.bar(x - width / 2, chart["CV_PR_AUC_Mean"], width, label="Grouped CV PR-AUC")
    pr_axis.bar(x + width / 2, chart["Validation_PR_AUC"], width, label="Validation PR-AUC")
    pr_axis.set_title("PR-AUC comparison")
    pr_axis.set_xticks(x, order)
    pr_axis.set_ylim(0, max(chart[["CV_PR_AUC_Mean", "Validation_PR_AUC"]].max()) * 1.18)
    pr_axis.grid(axis="y", alpha=0.25)
    pr_axis.legend(fontsize=8)

    component_axis = evidence_axes[1, 1]
    component_axis.bar(comp_frame["Representation"], comp_frame["Retained_Components"],
                       color=["#9bbbd4", "#165a88", "#4f8a68"])
    component_axis.set_title("Retained components")
    component_axis.set_ylabel("Components")
    component_axis.grid(axis="y", alpha=0.25)

    evidence_fig.suptitle("PCA/LDA visual evidence and comparison", fontsize=15, weight="bold")
    evidence_fig.tight_layout()
    evidence_fig.savefig(output_dir / "pca_lda_visual_evidence.png", dpi=180, bbox_inches="tight")
    plt.close(evidence_fig)

    # Round lel display bas; CSV saved abl el rounding.
    display(table.round(4))
    return table


if __name__ == "__main__":
    run_dimensionality_reduction()
