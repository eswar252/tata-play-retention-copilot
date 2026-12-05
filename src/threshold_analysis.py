
"""Select churn alert thresholds using validation business costs only."""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from features import build_modelling_table, make_data_splits
from preprocessing import build_preprocessor


FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def make_pipeline(classifier):
    """Create a pipeline with preprocessing and a classifier."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def tune_models(X_train, y_train):
    """Tune both models using five-fold cross-validation on training data."""
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    logistic_search = GridSearchCV(
        estimator=make_pipeline(LogisticRegression(max_iter=1000)),
        param_grid={
            "classifier__C": [0.01, 0.1, 1, 10, 100]
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    forest_search = GridSearchCV(
        estimator=make_pipeline(
            RandomForestClassifier(random_state=42)
        ),
        param_grid={
            "classifier__n_estimators": [50, 100, 150],
            "classifier__max_depth": [3, 4, 5, 6, 8],
            "classifier__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    print("Tuning Logistic Regression...")
    logistic_search.fit(X_train, y_train)

    print("Tuning Random Forest...")
    forest_search.fit(X_train, y_train)

    return {
        "Logistic Regression": logistic_search.best_estimator_,
        "Random Forest": forest_search.best_estimator_,
    }


def calculate_cost(y_true, predictions):
    """Calculate the business cost of false negatives and false positives."""
    false_negatives = int(((y_true == 1) & (predictions == 0)).sum())
    false_positives = int(((y_true == 0) & (predictions == 1)).sum())

    total_cost = (
        FALSE_NEGATIVE_COST * false_negatives
        + FALSE_POSITIVE_COST * false_positives
    )

    return false_negatives, false_positives, total_cost


def find_best_threshold(model_name, model, X_val, y_val):
    """Evaluate validation thresholds and return the lowest-cost threshold."""
    churn_probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in THRESHOLDS:
        predictions = (churn_probabilities >= threshold).astype(int)

        fn, fp, cost = calculate_cost(y_val, predictions)

        results.append({
            "threshold": threshold,
            "false_negatives": fn,
            "false_positives": fp,
            "total_cost_inr": cost,
        })

    results_df = pd.DataFrame(results)

    # Select the threshold with the lowest validation cost.
    best_row = results_df.loc[results_df["total_cost_inr"].idxmin()]

    print(f"\n{model_name}")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print("\nSelected threshold:", best_row["threshold"])
    print("False negatives:", int(best_row["false_negatives"]))
    print("False positives:", int(best_row["false_positives"]))
    print("Minimum validation cost: INR", int(best_row["total_cost_inr"]))

    return float(best_row["threshold"])


def main():
    """Tune models and select cost-based thresholds using validation data."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    X_val = splits["X_validation"]
    y_val = splits["y_validation"]

    print("=" * 60)
    print("PART B — COST-BASED THRESHOLD SELECTION")
    print("=" * 60)

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Test rows are not used in this script.")

    models = tune_models(X_train, y_train)

    selected_thresholds = {}

    for model_name, model in models.items():
        selected_thresholds[model_name] = find_best_threshold(
            model_name,
            model,
            X_val,
            y_val,
        )

    print("\nFINAL VALIDATION THRESHOLD SUMMARY")
    print("=" * 60)

    for model_name, threshold in selected_thresholds.items():
        print(f"{model_name}: threshold = {threshold:.2f}")

    print("\nThreshold selection completed.")
    print("These thresholds were selected using validation data only.")


if __name__ == "__main__":
    main()
