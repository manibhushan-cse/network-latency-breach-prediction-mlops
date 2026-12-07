"""Train candidates, tune RF on validation only, track experiments, freeze winner."""
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             confusion_matrix, classification_report)
from sklearn.ensemble import RandomForestClassifier
from .config import DATA_PROCESSED, ARTIFACTS, RAW_FEATURES, TARGET, ID_COL
from .pipeline import candidates, build_pipeline
from .validation import validate_frame

def load_split(version, split):
    df = pd.read_csv(DATA_PROCESSED / f"{version.lower()}_{split}.csv")
    validate_frame(df)
    return df

def metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()
    }

def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    versions = ["V1", "V2"]
    train = pd.concat([load_split(v, "train") for v in versions], ignore_index=True)
    val_by_version = {v: load_split(v, "validation") for v in versions}
    X_train, y_train = train[RAW_FEATURES], train[TARGET]
    X_val = pd.concat([d[RAW_FEATURES] for d in val_by_version.values()], ignore_index=True)
    y_val = pd.concat([d[TARGET] for d in val_by_version.values()], ignore_index=True)

    experiments = []
    models = candidates()
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        experiments.append((name, pipe, metrics(y_val, pred), {"candidate": name}))

    # Tune at least one candidate; selection is based only on validation macro-F1.
    tuned = []
    for n_estimators in [200, 400]:
        for min_leaf in [1, 3, 5]:
            pipe = build_pipeline(RandomForestClassifier(
                n_estimators=n_estimators, min_samples_leaf=min_leaf,
                max_features="sqrt", class_weight="balanced",
                random_state=21, n_jobs=-1
            ))
            pipe.fit(X_train, y_train)
            score = metrics(y_val, pipe.predict(X_val))
            tuned.append((score["macro_f1"], pipe, score,
                          {"n_estimators": n_estimators, "min_samples_leaf": min_leaf,
                           "max_features": "sqrt"}))
    best_tuned = max(tuned, key=lambda x: x[0])
    experiments.append(("tuned_random_forest", best_tuned[1], best_tuned[2], best_tuned[3]))

    # Persist validation comparison and MLflow runs where available.
    rows = []
    for name, pipe, score, params in experiments:
        rows.append({"model": name, **{k:v for k,v in score.items() if k != "confusion_matrix"},
                     "confusion_matrix": json.dumps(score["confusion_matrix"]), "parameters": json.dumps(params)})
        try:
            import mlflow
            with mlflow.start_run(run_name=name):
                mlflow.log_param("data_versions", "V1+V2")
                mlflow.log_param("selection_split", "validation")
                for k, v in params.items():
                    mlflow.log_param(k, v)
                for k, v in score.items():
                    if k != "confusion_matrix":
                        mlflow.log_metric(k, v)
                mlflow.log_text(json.dumps(score["confusion_matrix"]), "confusion_matrix.json")
                mlflow.sklearn.log_model(
    pipe,
    "model",
    skops_trusted_types=[
        "numpy.dtype",
        "src.features.FeatureEngineer",
        "sklearn.tree._tree.Tree",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
    ]
)
        except ImportError:
            pass

    comparison = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(ARTIFACTS / "validation_model_comparison.csv", index=False)
    # Select solely by validation macro-F1.
    winner_name = comparison.iloc[0]["model"]
    winner = next(item[1] for item in experiments if item[0] == winner_name)
    baseline = next(item[1] for item in experiments if item[0] == "logistic_regression")
    joblib.dump(winner, ARTIFACTS / "final_pipeline.joblib")
    joblib.dump(baseline, ARTIFACTS / "baseline_logistic_pipeline.joblib")
    (ARTIFACTS / "model_metadata.json").write_text(json.dumps({
        "selected_model": winner_name,
        "selection_metric": "validation_macro_f1",
        "data_versions": versions,
        "feature_columns": RAW_FEATURES,
        "model_features": __import__("src.features", fromlist=["MODEL_FEATURES"]).MODEL_FEATURES,
        "frozen": True
    }, indent=2))

    # Locked test evaluation occurs only after the validation winner is frozen.
    test_parts = {v: load_split(v, "test") for v in versions}
    test_parts["POOLED"] = pd.concat(test_parts.values(), ignore_index=True)
    test_rows = []
    for v, df in test_parts.items():
        for label, model in [("selected_model", winner), ("logistic_baseline", baseline)]:
            result = metrics(df[TARGET], model.predict(df[RAW_FEATURES]))
            test_rows.append({"dataset": v, "model": label, **{
                k: json.dumps(val) if k == "confusion_matrix" else val
                for k, val in result.items()
            }})
    pd.DataFrame(test_rows).to_csv(ARTIFACTS / "locked_test_results.csv", index=False)
    print("Selected using validation only:", winner_name)
    print(comparison[["model", "macro_f1", "precision_macro", "recall_macro", "accuracy"]].to_string(index=False))
    print(pd.DataFrame(test_rows).to_string(index=False))

if __name__ == "__main__":
    main()
