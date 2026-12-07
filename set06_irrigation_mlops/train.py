"""Train, tune, compare and register Set 06 regression models."""
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from features import FeatureEngineer, RAW_FEATURES, ALL_FEATURES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
STORE_DIR = ROOT / "feature_store"
TARGET = "water_requirement_m3"
EXPERIMENT_NAME = "Set06_Irrigation_Water_Requirement"


def load_split(version, split):
    return pd.read_csv(DATA_DIR / f"{version}_{split}.csv")


def make_pipeline(estimator):
    preprocessing = ColumnTransformer(
        [("numeric", StandardScaler(), ALL_FEATURES)],
        remainder="drop",
    )
    return Pipeline([
        ("features", FeatureEngineer()),
        ("preprocess", preprocessing),
        ("model", estimator),
    ])


def metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    train_frames = [load_split(v, "train") for v in ("v1", "v2")]
    val_frames = [load_split(v, "validation") for v in ("v1", "v2")]
    train_df = pd.concat(train_frames, ignore_index=True)
    val_df = pd.concat(val_frames, ignore_index=True)

    # Save a reusable feature-store artifact for the two raw datasets.
    for version in ("v1", "v2"):
        raw = pd.read_csv(ROOT / "data" / "raw" / f"irrigation_{version}.csv")
        transformed = FeatureEngineer().fit_transform(raw[RAW_FEATURES])
        store = pd.concat(
            [raw[["record_id", TARGET]].reset_index(drop=True),
             pd.DataFrame(transformed, columns=ALL_FEATURES)],
            axis=1,
        )
        store.to_csv(STORE_DIR / f"{version}_features.csv", index=False)

    X_train, y_train = train_df[RAW_FEATURES], train_df[TARGET]
    X_val, y_val = val_df[RAW_FEATURES], val_df[TARGET]

    candidates = {
        "Ridge": make_pipeline(Ridge()),
        "RandomForest": make_pipeline(RandomForestRegressor(
            n_estimators=250, random_state=42, n_jobs=-1
        )),
    }

    # Tune Extra Trees using training data only; validation remains the selection set.
    extra_trees = make_pipeline(ExtraTreesRegressor(random_state=42, n_jobs=-1))
    search = GridSearchCV(
        extra_trees,
        param_grid={
            "model__n_estimators": [200, 350],
            "model__max_depth": [None, 14],
            "model__min_samples_leaf": [1, 2],
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    candidates["TunedExtraTrees"] = search.best_estimator_

    mlflow.set_experiment(EXPERIMENT_NAME)
    validation_results = {}
    fitted = {}

    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            predictions = model.predict(X_val)
            score = metrics(y_val, predictions)
            validation_results[name] = score
            fitted[name] = model
            mlflow.log_param("model_name", name)
            mlflow.log_param("training_rows", len(train_df))
            mlflow.log_param("data_versions", "V1+V2")
            mlflow.log_metrics({f"validation_{k}": v for k, v in score.items()})
            if name == "TunedExtraTrees":
                mlflow.log_params(search.best_params_)
            mlflow.sklearn.log_model(model, name="model")

    # RMSE is the primary metric; model selection uses validation data only.
    best_name = min(validation_results, key=lambda n: validation_results[n]["rmse"])
    best_model = fitted[best_name]
    joblib.dump(best_model, MODEL_DIR / "irrigation_model.joblib")

    # Locked test evaluation happens only after model selection.
    test_results = {}
    for version in ("v1", "v2"):
        test_df = load_split(version, "test")
        test_results[version] = metrics(
            test_df[TARGET], best_model.predict(test_df[RAW_FEATURES])
        )
    pooled_test = pd.concat(
        [load_split("v1", "test"), load_split("v2", "test")],
        ignore_index=True,
    )
    test_results["pooled"] = metrics(
        pooled_test[TARGET], best_model.predict(pooled_test[RAW_FEATURES])
    )

    report = {
        "selected_model": best_name,
        "selection_metric": "validation RMSE (lower is better)",
        "validation_results": validation_results,
        "locked_test_results": test_results,
        "tuned_extra_trees_parameters": search.best_params_,
    }
    (MODEL_DIR / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Register the selected fitted model in the local MLflow model registry.
    try:
        with mlflow.start_run(run_name=f"register_{best_name}"):
            mlflow.log_param("selected_model", best_name)
            mlflow.log_metrics({
                f"locked_test_{k}": v for k, v in test_results["pooled"].items()
            })
            mlflow.sklearn.log_model(
                best_model,
                name="selected_model",
                registered_model_name="IrrigationWaterRequirementModel",
            )
    except Exception as exc:
        warnings.warn(
            "Model artifact was saved with joblib, but MLflow registry registration "
            f"was not completed: {exc}"
        )

    print(json.dumps(report, indent=2))
    print(f"\nSaved final model: {MODEL_DIR / 'irrigation_model.joblib'}")


if __name__ == "__main__":
    main()
