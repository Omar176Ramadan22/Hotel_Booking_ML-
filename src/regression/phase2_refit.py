import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from src.data.preparation import load_config
from src.data.rules import write_training_limits
from src.data.training import prepare_training_data
from src.features.columns import feature_columns
from src.regression.artifacts import write_metadata
from src.regression.models import MODELS, get_pipeline


EXPERIMENT_DIR = Path("outputs/phase2_analysis/experiments")


def selected_parameters(model_name):
    if model_name not in MODELS:
        raise ValueError(f"Unknown regression model: {model_name}")
    directory = EXPERIMENT_DIR / f"{model_name}_search"
    if model_name == "ridge":
        source = directory / "ridge_selected_params.json"
        parameters = json.loads(source.read_text(encoding="utf-8"))["best_params"]
    else:
        source = directory / f"{model_name}_search_summary.json"
        summary = json.loads(source.read_text(encoding="utf-8"))
        parameters = {**summary["original_params"], **summary["selected_search_params"]}
    if parameters.get("model__random_state", 42) != 42:
        raise ValueError("The recorded Phase 2 seed must be 42.")
    return {**parameters, "model__random_state": 42}, source


def run_phase2_refit(model_name, output_dir=None):
    """Reproduce one candidate from its recorded recipe, without a search."""
    parameters, source = selected_parameters(model_name)
    directory = Path("artifacts/phase2_candidates") if output_dir is None else Path(output_dir)
    artifact = directory / f"regression_{model_name}_phase2_candidate.joblib"
    protocol_path = EXPERIMENT_DIR / "ridge_search/ridge_protocol.json"
    return _refit_recipe(model_name, parameters, source, protocol_path, artifact, "phase2_candidate")


def run_optuna_refit(output_dir=None):
    from src.evaluation.comparison import deployment_candidate

    approved = deployment_candidate(include_evaluation=False)
    if approved is None:
        raise ValueError("No approved Optuna deployment recipe is recorded.")
    source = Path("outputs/experiments/optuna_xgboost_gap/selection.json")
    parameters = json.loads(source.read_text())["selected"]["parameters"]
    directory = Path(approved["artifact_path"]).parent if output_dir is None else Path(output_dir)
    artifact = directory / "regression_xgboost_gap_candidate.joblib"
    return _refit_recipe("xgboost", parameters, source, source.parent / "protocol.json",
                         artifact, "optuna_gap_experiment")


def _refit_recipe(model_name, parameters, source, protocol_path, artifact, stage):
    directory = artifact.parent
    paths = [artifact, artifact.with_suffix(".bounds.json"), Path(str(artifact) + ".meta.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Candidate files already exist for {model_name}; use a new --output-dir.")
    cfg = load_config()
    if cfg["random_state"] != 42:
        raise ValueError("Phase 2 reproduction requires the recorded seed 42.")
    prep = prepare_training_data(config=cfg)
    protocol = json.loads(protocol_path.read_text())
    membership = hashlib.sha256(prep.X_train.index.to_numpy(dtype=np.int64).tobytes()).hexdigest()
    if (len(prep.X_train) != protocol["training_rows"]
            or membership != protocol["training_membership_sha256"]):
        raise ValueError("Training membership differs from the recorded Phase 2 protocol.")
    # The factory creates fresh preprocessing and an unfitted estimator.
    pipeline = get_pipeline(model_name, parameters)
    pipeline.fit(prep.X_train, prep.y_train)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact)
    write_training_limits(artifact, prep.X_train, feature_columns("regression")[0])
    write_metadata(artifact, model_name, stage, pipeline, 42, len(prep.X_train))
    metadata = json.loads(paths[2].read_text())
    metadata.update(selected_params=parameters, recipe_source=str(source),
                    recipe_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    fit_scope="original training partition only",
                    training_membership_sha256=membership)
    paths[2].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Reproduced {model_name} {stage} on {len(prep.X_train)} training rows: {artifact}")
    return artifact
