"""End-to-end classification workflow. Run with: python -m classification.run_all"""

from .EDA.eda import run as run_eda
from .config import (RUN_PCA_LDA, RUN_PERMUTATION_IMPORTANCE,
                     RUN_TEMPORAL_CHECK, get_output_dir)
from .evaluation.candidates import train_candidates
from .evaluation.diagnostics import run_validation_diagnostics
from .evaluation.feature_sensitivity import run_feature_sensitivity
from .evaluation.final_test import evaluate_and_save
from .evaluation.model_selection import select_models
from .evaluation.dimensionality_reduction import run_dimensionality_reduction
from .preprocessing.preprocessing import get_data


def main():
    data = get_data()
    print("=" * 78, "\n1) Training-only EDA and feature audit")
    run_eda()
    print("=" * 78, "\n2) Baseline, Optuna-tuned, and stacking candidates")
    results = train_candidates()

    if RUN_PCA_LDA:
        print("=" * 78, "\n3) PCA/LDA comparison")
        run_dimensionality_reduction()

    print("=" * 78, "\n4) Validation-only model and threshold selection")
    selection = select_models(results, data.y_val)
    selected_result = next(row for row in results if row["name"] == selection["winner"])

    print("=" * 78, "\n5) Feature timing sensitivity and validation diagnostics")
    run_feature_sensitivity(results)
    if RUN_PERMUTATION_IMPORTANCE or RUN_TEMPORAL_CHECK:
        run_validation_diagnostics(selected_result, selection["thresholds"][selection["winner"]])

    print("=" * 78, "\n6) Locked final test evaluation and saving all candidate models")
    evaluate_and_save(results, selection)
    print("Complete. Artifacts:", get_output_dir().resolve())
    print("The run created outputs only; source files and notebooks are not rewritten during execution.")


if __name__ == "__main__":
    main()
