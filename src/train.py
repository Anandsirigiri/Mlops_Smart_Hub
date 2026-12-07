"""Model training, hyperparameter tuning, MLflow tracking/registration, and locked test evaluation."""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    BASELINE_PIPELINE_PATH,
    FINAL_PIPELINE_PATH,
    MLFLOW_DB_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLRUNS_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_FEATURES,
    REGISTERED_MODEL_NAME,
    SPLIT_SEED,
    TARGET_COLUMN,
    V1_RAW_PATH,
    V2_RAW_PATH,
)
from src.features import EVHubFeatureEngineer


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    """Compute macro F1 (primary), precision, recall, accuracy, ROC-AUC, and confusion matrix."""
    metrics: dict[str, Any] = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def _get_positive_proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def train_and_evaluate(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, Any]:
    """Run all training, tuning, MLflow tracking, model selection (val only), and test evaluation."""
    v1_train = pd.read_csv(processed_dir / "v1_train.csv")
    v1_val = pd.read_csv(processed_dir / "v1_val.csv")
    v1_test = pd.read_csv(processed_dir / "v1_test.csv")

    v2_train = pd.read_csv(processed_dir / "v2_train.csv")
    v2_val = pd.read_csv(processed_dir / "v2_val.csv")
    v2_test = pd.read_csv(processed_dir / "v2_test.csv")

    pooled_train = pd.read_csv(processed_dir / "pooled_train.csv")
    pooled_val = pd.read_csv(processed_dir / "pooled_val.csv")
    pooled_test = pd.read_csv(processed_dir / "pooled_test.csv")

    X_train_v1, y_train_v1 = v1_train[RAW_FEATURES], v1_train[TARGET_COLUMN].values
    X_train, y_train = pooled_train[RAW_FEATURES], pooled_train[TARGET_COLUMN].values
    X_val, y_val = pooled_val[RAW_FEATURES], pooled_val[TARGET_COLUMN].values
    X_v1_val, y_v1_val = v1_val[RAW_FEATURES], v1_val[TARGET_COLUMN].values
    X_v2_val, y_v2_val = v2_val[RAW_FEATURES], v2_val[TARGET_COLUMN].values

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME, artifact_location=MLRUNS_DIR.as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    v1_hash = _sha256(V1_RAW_PATH)
    v2_hash = _sha256(V2_RAW_PATH)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)

    # Candidate definitions (algorithm + optional grid search on training CV only)
    candidates = [
        {
            "name": "LogisticRegression_V1_Only",
            "data_version": "V1_only",
            "X_tr": X_train_v1,
            "y_tr": y_train_v1,
            "feature_set": "raw_only",
            "estimator": LogisticRegression(max_iter=1000, random_state=SPLIT_SEED),
            "param_grid": None,
            "is_baseline": False,
        },
        {
            "name": "LogisticRegression_Baseline",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_only",
            "estimator": LogisticRegression(max_iter=1000, random_state=SPLIT_SEED),
            "param_grid": None,
            "is_baseline": True,
        },
        {
            "name": "LogisticRegression_Tuned",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_demand",
            "estimator": LogisticRegression(max_iter=1500, random_state=SPLIT_SEED),
            "param_grid": {
                "feature_engineer__feature_set": ["raw_plus_demand", "raw_plus_all_engineered"],
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
            },
            "is_baseline": False,
        },
        {
            "name": "RandomForest_Default",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_all_engineered",
            "estimator": RandomForestClassifier(n_estimators=200, random_state=SPLIT_SEED, n_jobs=-1),
            "param_grid": None,
            "is_baseline": False,
        },
        {
            "name": "RandomForest_Tuned",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_all_engineered",
            "estimator": RandomForestClassifier(random_state=SPLIT_SEED, n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
            "is_baseline": False,
        },
        {
            "name": "XGBoost_Tuned",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_all_engineered",
            "estimator": XGBClassifier(
                random_state=SPLIT_SEED,
                eval_metric="logloss",
                n_jobs=1,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__subsample": [0.85, 1.0],
            },
            "is_baseline": False,
        },
        {
            "name": "LightGBM_Tuned",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_all_engineered",
            "estimator": LGBMClassifier(random_state=SPLIT_SEED, verbose=-1, n_jobs=1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__num_leaves": [7, 15],
            },
            "is_baseline": False,
        },
        {
            "name": "SVC_Tuned",
            "data_version": "V1+V2_pooled",
            "X_tr": X_train,
            "y_tr": y_train,
            "feature_set": "raw_plus_demand",
            "estimator": CalibratedClassifierCV(SVC(random_state=SPLIT_SEED), cv=3, ensemble=False),
            "param_grid": {
                "feature_engineer__feature_set": ["raw_plus_demand", "raw_plus_all_engineered"],
                "classifier__estimator__C": [0.25, 1.0, 4.0, 10.0],
                "classifier__estimator__gamma": ["scale", 0.05, 0.1],
                "classifier__estimator__kernel": ["rbf", "linear"],
            },
            "is_baseline": False,
        },
    ]

    val_records = []
    trained_pipelines: dict[str, Pipeline] = {}
    run_ids: dict[str, str] = {}

    for spec in candidates:
        name = spec["name"]
        base_pipe = Pipeline(
            [
                ("feature_engineer", EVHubFeatureEngineer(feature_set=spec["feature_set"])),
                ("scaler", StandardScaler()),
                ("classifier", spec["estimator"]),
            ]
        )

        with mlflow.start_run(run_name=name) as run:
            if spec["param_grid"]:
                search = GridSearchCV(
                    base_pipe,
                    param_grid=spec["param_grid"],
                    scoring="f1_macro",
                    cv=cv,
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(spec["X_tr"], spec["y_tr"])
                fitted_pipe = search.best_estimator_
                best_params = search.best_params_
                cv_best_f1 = float(search.best_score_)
            else:
                fitted_pipe = base_pipe.fit(spec["X_tr"], spec["y_tr"])
                best_params = {"default": "true"}
                cv_best_f1 = None

            # Validation evaluation ONLY (never touch locked test set here)
            val_pred = fitted_pipe.predict(X_val)
            val_prob = _get_positive_proba(fitted_pipe, X_val)
            val_metrics = compute_classification_metrics(y_val, val_pred, val_prob)

            v1_val_metrics = compute_classification_metrics(
                y_v1_val, fitted_pipe.predict(X_v1_val), _get_positive_proba(fitted_pipe, X_v1_val)
            )
            v2_val_metrics = compute_classification_metrics(
                y_v2_val, fitted_pipe.predict(X_v2_val), _get_positive_proba(fitted_pipe, X_v2_val)
            )

            chosen_fs = fitted_pipe.named_steps["feature_engineer"].feature_set
            mlflow.log_params(
                {
                    "candidate_name": name,
                    "data_version": spec["data_version"],
                    "feature_set": chosen_fs,
                    "n_train_rows": len(spec["X_tr"]),
                    "split_seed": SPLIT_SEED,
                    "v1_sha256": v1_hash,
                    "v2_sha256": v2_hash,
                    **{k.replace("classifier__", ""): v for k, v in best_params.items()},
                }
            )
            mlflow.log_metrics(
                {
                    "val_f1_macro": val_metrics["f1_macro"],
                    "val_precision_macro": val_metrics["precision_macro"],
                    "val_recall_macro": val_metrics["recall_macro"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_roc_auc": val_metrics.get("roc_auc", 0.0),
                    "v1_val_f1_macro": v1_val_metrics["f1_macro"],
                    "v2_val_f1_macro": v2_val_metrics["f1_macro"],
                    **({"cv_f1_macro": cv_best_f1} if cv_best_f1 is not None else {}),
                }
            )
            mlflow.log_dict(
                {"pooled_val_cm": val_metrics["confusion_matrix"]},
                "validation_confusion_matrix.json",
            )
            mlflow.sklearn.log_model(
                fitted_pipe,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            trained_pipelines[name] = fitted_pipe
            run_ids[name] = run.info.run_id

            val_records.append(
                {
                    "model_name": name,
                    "data_version": spec["data_version"],
                    "feature_set": chosen_fs,
                    "val_f1_macro": round(val_metrics["f1_macro"], 4),
                    "val_precision_macro": round(val_metrics["precision_macro"], 4),
                    "val_recall_macro": round(val_metrics["recall_macro"], 4),
                    "val_accuracy": round(val_metrics["accuracy"], 4),
                    "val_roc_auc": round(val_metrics.get("roc_auc", 0.0), 4),
                    "v1_val_f1_macro": round(v1_val_metrics["f1_macro"], 4),
                    "v2_val_f1_macro": round(v2_val_metrics["f1_macro"], 4),
                    "val_confusion_matrix": str(val_metrics["confusion_matrix"]),
                    "best_params": json.dumps(best_params),
                    "mlflow_run_id": run.info.run_id,
                }
            )

    val_df = pd.DataFrame(val_records).sort_values(
        by=["val_f1_macro", "val_accuracy", "val_roc_auc"], ascending=False
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(MODELS_DIR / "validation_comparison.csv", index=False)

    # Select best model STRICTLY on pooled validation macro F1-score
    best_row = val_df.iloc[0]
    best_model_name = str(best_row["model_name"])
    best_run_id = str(best_row["mlflow_run_id"])
    final_pipeline = trained_pipelines[best_model_name]
    baseline_pipeline = trained_pipelines["LogisticRegression_Baseline"]

    # Register best model in MLflow Model Registry
    model_uri = f"runs:/{best_run_id}/model"
    reg_details = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="production",
        version=reg_details.version,
    )

    # Freeze pipelines locally for FastAPI serving & predict.py
    joblib.dump(final_pipeline, FINAL_PIPELINE_PATH)
    joblib.dump(baseline_pipeline, BASELINE_PIPELINE_PATH)

    # Locked Test Set Evaluation (V1, V2, Pooled) for Final Model & Baseline
    test_splits = {
        "V1_test": (v1_test[RAW_FEATURES], v1_test[TARGET_COLUMN].values),
        "V2_test": (v2_test[RAW_FEATURES], v2_test[TARGET_COLUMN].values),
        "Pooled_test": (pooled_test[RAW_FEATURES], pooled_test[TARGET_COLUMN].values),
    }

    test_results: dict[str, dict[str, Any]] = {}
    for label, pipe in [("Final_Model", final_pipeline), ("Baseline_LogisticRegression", baseline_pipeline)]:
        test_results[label] = {}
        for split_name, (X_te, y_te) in test_splits.items():
            preds = pipe.predict(X_te)
            probs = _get_positive_proba(pipe, X_te)
            test_results[label][split_name] = compute_classification_metrics(y_te, preds, probs)

    # Log locked test summary to MLflow under the winning run
    with mlflow.start_run(run_id=best_run_id):
        for split_name, m in test_results["Final_Model"].items():
            mlflow.log_metrics(
                {
                    f"test_{split_name}_f1_macro": m["f1_macro"],
                    f"test_{split_name}_accuracy": m["accuracy"],
                    f"test_{split_name}_precision_macro": m["precision_macro"],
                    f"test_{split_name}_recall_macro": m["recall_macro"],
                }
            )

    metadata = {
        "selected_model_name": best_model_name,
        "baseline_model_name": "LogisticRegression_Baseline",
        "selection_criterion": "val_f1_macro (validation data only)",
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(reg_details.version),
        "registered_model_alias": "production",
        "mlflow_best_run_id": best_run_id,
        "mlflow_experiment_name": MLFLOW_EXPERIMENT_NAME,
        "data_versions": {
            "V1": {"rows": 800, "seed": 42, "sha256": v1_hash},
            "V2": {"rows": 400, "seed": 43, "sha256": v2_hash},
        },
        "locked_test_evaluation": test_results,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (MODELS_DIR / "test_evaluation.json").write_text(json.dumps(test_results, indent=2), encoding="utf-8")

    print("\n=== Validation Leaderboard (Selection on Validation Data Only) ===")
    print(
        val_df[
            [
                "model_name",
                "data_version",
                "val_f1_macro",
                "val_precision_macro",
                "val_recall_macro",
                "val_accuracy",
                "v1_val_f1_macro",
                "v2_val_f1_macro",
            ]
        ].to_string(index=False)
    )
    print(f"\nSelected & Registered Best Model: {best_model_name} (MLflow v{reg_details.version}, alias=production)")
    print("\n=== Locked Test Set Evaluation ===")
    for model_label, split_dict in test_results.items():
        print(f"\n[{model_label}]")
        for s_name, m in split_dict.items():
            print(
                f"  {s_name:12s} | F1-macro={m['f1_macro']:.4f} | "
                f"Prec={m['precision_macro']:.4f} | Rec={m['recall_macro']:.4f} | "
                f"Acc={m['accuracy']:.4f} | CM={m['confusion_matrix']}"
            )

    return metadata


if __name__ == "__main__":
    train_and_evaluate()
