
"""Evaluate tuned churn models once on the untouched test set."""

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from features import build_modelling_table, make_data_splits
from preprocessing import build_preprocessor


FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

# These thresholds were selected earlier using validation data only.
SELECTED_THRESHOLDS = {
    "Logistic Regression": 0.20,
    "Random Forest": 0.30,
}


def make_pipeline(classifier):
    """Create a pipeline with preprocessing and a classifier."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def tune_models(X_train, y_train):
    """Tune both models using training data and five-fold cross-validation."""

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

    print("Tuning Logistic Regression on training data...")
    logistic_search.fit(X_train, y_train)

    print("Tuning Random Forest on training data...")
    forest_search.fit(X_train, y_train)

    return {
        "Logistic Regression": logistic_search.best_estimator_,
        "Random Forest": forest_search.best_estimator_,
    }


def calculate_business_cost(false_negatives, false_positives):
    """Calculate retention cost from missed churners and unnecessary offers."""
    return (
        FALSE_NEGATIVE_COST * false_negatives
        + FALSE_POSITIVE_COST * false_positives
    )


def evaluate_model(name, model, X_test, y_test, threshold):
    """Evaluate one tuned model on test data using its fixed threshold."""

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    accuracy = accuracy_score(y_test, predictions)

    total_cost = calculate_business_cost(fn, fp)

    print(f"\n{name}")
    print("=" * 55)
    print(f"Selected validation threshold: {threshold:.2f}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print(f"Total business cost: INR {total_cost:,}")

    return {
        "model": name,
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_cost_inr": total_cost,
        "probabilities": probabilities,
        "predictions": predictions,
    }


def main():
    """Tune on training data and evaluate both models on test data once."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    print("=" * 60)
    print("PART B — FINAL TEST-SET EVALUATION")
    print("=" * 60)

    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Test churners:", int(y_test.sum()))
    print("Thresholds were fixed using validation data only.")

    # Grid searches use training data only.
    models = tune_models(X_train, y_train)

    # Test set is used here for final evaluation only.
    results = []

    for model_name, model in models.items():
        result = evaluate_model(
            model_name,
            model,
            X_test,
            y_test,
            SELECTED_THRESHOLDS[model_name],
        )
        results.append(result)

    # Compare with the two required business policies.
    total_test_churners = int(y_test.sum())
    total_test_stayers = len(y_test) - total_test_churners

    no_action_cost = FALSE_NEGATIVE_COST * total_test_churners
    offer_everyone_cost = FALSE_POSITIVE_COST * total_test_stayers

    print("\nBUSINESS POLICY COMPARISON")
    print("=" * 60)
    print(f"No action cost: INR {no_action_cost:,}")
    print(f"Offer everybody cost: INR {offer_everyone_cost:,}")

    for result in results:
        print(
            f"{result['model']} cost: "
            f"INR {result['total_cost_inr']:,}"
        )

    print("\nASSESSMENT ACCEPTANCE CHECKS")
    print("=" * 60)

    selected = next(
        result for result in results
        if result["model"] == "Random Forest"
    )

    maximum_allowed_cost = 0.60 * no_action_cost

    print(
        "Random Forest cost <= 60% of no-action cost:",
        selected["total_cost_inr"] <= maximum_allowed_cost,
    )
    print(
        "Random Forest recall >= 0.55:",
        selected["recall"] >= 0.55,
    )
    print(
        "Random Forest F1 >= 0.50:",
        selected["f1"] >= 0.50,
    )

    print("\nFinal test evaluation completed.")


if __name__ == "__main__":
    main()
