
"""Inspect model explanations, save the selected model and generate test scores."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from features import build_modelling_table, make_data_splits
from preprocessing import build_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SELECTED_RF_THRESHOLD = 0.30
LOGISTIC_THRESHOLD = 0.20


def make_pipeline(classifier):
    """Create a pipeline containing preprocessing and a classifier."""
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
        estimator=make_pipeline(
            LogisticRegression(max_iter=1000)
        ),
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

    return logistic_search.best_estimator_, forest_search.best_estimator_


def display_feature_importance(forest_model):
    """Print the five most important Random Forest features."""
    preprocessor = forest_model.named_steps["preprocessor"]
    classifier = forest_model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_table = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values(
        by="importance",
        ascending=False,
    )

    print("\nTOP FIVE RANDOM FOREST FEATURES")
    print("=" * 60)
    print(importance_table.head(5).to_string(index=False))


def display_logistic_coefficients(logistic_model):
    """Print Logistic Regression coefficients and their business direction."""
    preprocessor = logistic_model.named_steps["preprocessor"]
    classifier = logistic_model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    coefficient_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
    })

    coefficient_table["direction"] = np.where(
        coefficient_table["coefficient"] > 0,
        "Positive",
        "Negative",
    )

    coefficient_table["absolute_coefficient"] = (
        coefficient_table["coefficient"].abs()
    )

    coefficient_table = coefficient_table.sort_values(
        by="absolute_coefficient",
        ascending=False,
    )

    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print("=" * 60)
    print(
        coefficient_table[
            ["feature", "coefficient", "direction"]
        ].head(15).to_string(index=False)
    )


def save_and_verify_model(forest_model, X_test):
    """Save the Random Forest, reload it and verify exact test predictions."""

    model_path = OUTPUT_DIR / "churn_model.joblib"

    # Original probabilities and predictions before saving.
    original_probabilities = forest_model.predict_proba(X_test)[:, 1]
    original_predictions = (
        original_probabilities >= SELECTED_RF_THRESHOLD
    ).astype(int)

    joblib.dump(forest_model, model_path)

    # Reload the saved model.
    loaded_model = joblib.load(model_path)

    reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]
    reloaded_predictions = (
        reloaded_probabilities >= SELECTED_RF_THRESHOLD
    ).astype(int)

    probabilities_match = np.array_equal(
        original_probabilities,
        reloaded_probabilities,
    )

    predictions_match = np.array_equal(
        original_predictions,
        reloaded_predictions,
    )

    print("\nMODEL SAVE AND RELOAD VERIFICATION")
    print("=" * 60)
    print("Saved model:", model_path)
    print("Probabilities reproduced exactly:", probabilities_match)
    print("Threshold-based predictions reproduced exactly:", predictions_match)

    if not probabilities_match or not predictions_match:
        raise AssertionError("Reloaded model did not reproduce the original results.")

    return reloaded_probabilities


def save_test_scores(ids_test, probabilities, y_test):
    """Save one test score row per subscriber with the actual churn label."""

    scores = pd.DataFrame({
        "subscriber_id": ids_test.to_numpy(),
        "churn_probability": probabilities,
        "churned": y_test.to_numpy(),
    })

    scores_path = OUTPUT_DIR / "test_scores.csv"
    scores.to_csv(scores_path, index=False)

    print("\nTEST SCORES FILE")
    print("=" * 60)
    print("Saved:", scores_path)
    print("Number of rows:", len(scores))
    print("Columns:", list(scores.columns))
    print("\nFirst five rows:")
    print(scores.head().to_string(index=False))


def main():
    """Train, explain, save and score the selected churn model."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    X_test = splits["X_test"]
    y_test = splits["y_test"]
    ids_test = splits["ids_test"]

    print("=" * 60)
    print("PART B — FEATURE IMPORTANCE AND MODEL PERSISTENCE")
    print("=" * 60)
    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Selected Random Forest threshold:", SELECTED_RF_THRESHOLD)
    print("Test threshold was fixed using validation data.")

    logistic_model, forest_model = tune_models(X_train, y_train)

    # Explain both models.
    display_feature_importance(forest_model)
    display_logistic_coefficients(logistic_model)

    # Save and verify the selected Random Forest model.
    test_probabilities = save_and_verify_model(
        forest_model,
        X_test,
    )

    # Save the required 480-row test score file.
    save_test_scores(
        ids_test,
        test_probabilities,
        y_test,
    )

    print("\nPart B model persistence and scoring completed.")


if __name__ == "__main__":
    main()
