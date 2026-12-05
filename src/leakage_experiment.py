
"""Demonstrate the effect of data leakage on churn prediction.

Both experiments are trained on training data and evaluated on
validation data. The final test set is not used here.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    build_modelling_table,
    make_data_splits,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
)


def make_random_forest_pipeline(numeric_columns, categorical_columns):
    """Create a preprocessing and random forest pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                ),
            ),
        ]
    )

    return pipeline


def evaluate_experiment(name, pipeline, X_train, y_train, X_validation,
                        y_validation):
    """Fit on training data and report validation metrics."""

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    churn_f1 = f1_score(
        y_validation,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    print(f"\n{name}")
    print("-" * 45)
    print(f"Validation accuracy: {accuracy:.3f}")
    print(f"Validation churn F1: {churn_f1:.3f}")

    return {
        "experiment": name,
        "validation_accuracy": accuracy,
        "validation_churn_f1": churn_f1,
    }


def main():
    """Run approved-feature and leakage-feature experiments."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    # Approved features only.
    X_train = splits["X_train"].copy()
    X_validation = splits["X_validation"].copy()

    y_train = splits["y_train"]
    y_validation = splits["y_validation"]

    approved_pipeline = make_random_forest_pipeline(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )

    approved_results = evaluate_experiment(
        "EXPERIMENT A - WITHOUT LEAKAGE",
        approved_pipeline,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    # Prepare the two prohibited columns.
    leakage_table = model_table[
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + LEAKAGE_COLUMNS
    ].copy()

    # Ensure the next-cycle recharge column is numeric.
    # Missing values remain missing; the median imputer handles them.
    leakage_table["next_cycle_recharge_inr"] = pd.to_numeric(
        leakage_table["next_cycle_recharge_inr"],
        errors="coerce",
    )

    leakage_numeric = (
        NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    )

    leakage_categorical = (
        CATEGORICAL_FEATURES + ["closure_request_logged"]
    )

    # Preserve the exact train/validation row assignments.
    X_train_leaky = leakage_table.loc[X_train.index].copy()
    X_validation_leaky = leakage_table.loc[
        X_validation.index
    ].copy()

    leakage_pipeline = make_random_forest_pipeline(
        leakage_numeric,
        leakage_categorical,
    )

    leakage_results = evaluate_experiment(
        "EXPERIMENT B - WITH LEAKAGE",
        leakage_pipeline,
        X_train_leaky,
        y_train,
        X_validation_leaky,
        y_validation,
    )

    print("\nCOMPARISON")
    print("=" * 55)

    results = pd.DataFrame(
        [approved_results, leakage_results]
    )

    print(results.to_string(index=False))

    print("\nIMPORTANT:")
    print("Both experiments used the same train/validation split.")
    print("The test set was not used.")
    print("Missing next-cycle recharge values were not filled with zero.")


if __name__ == "__main__":
    main()
