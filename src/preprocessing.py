
"""Build and validate the Part B preprocessing pipeline."""

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_modelling_table,
    make_data_splits,
)


def build_preprocessor():
    """Create numeric and categorical preprocessing pipelines."""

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

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def check_no_missing_values(data):
    """Check that transformed data contains no missing values."""

    if sparse.issparse(data):
        return not np.isnan(data.data).any()

    return not np.isnan(data).any()


def main():
    """Fit preprocessing on training rows and validate all splits."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    X_train = splits["X_train"]
    X_validation = splits["X_validation"]
    X_test = splits["X_test"]

    preprocessor = build_preprocessor()

    # Fit ONLY on training data.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform other sets without fitting.
    X_validation_processed = preprocessor.transform(X_validation)
    X_test_processed = preprocessor.transform(X_test)

    print("\nPART B - PREPROCESSING CHECK")
    print("=" * 50)

    print("Training shape:", X_train_processed.shape)
    print("Validation shape:", X_validation_processed.shape)
    print("Test shape:", X_test_processed.shape)

    feature_names = preprocessor.get_feature_names_out()
    print("\nOutput feature columns:", len(feature_names))

    numeric_transformer = (
        preprocessor.named_transformers_["numeric"]
    )

    imputer = numeric_transformer.named_steps["imputer"]
    scaler = numeric_transformer.named_steps["scaler"]

    age_index = NUMERIC_FEATURES.index("age")
    tenure_index = NUMERIC_FEATURES.index("tenure_months")

    print("\nTraining median age:", imputer.statistics_[age_index])

    print(
        "Training scaler mean tenure:",
        scaler.mean_[tenure_index]
    )

    print(
        "Full-data mean tenure:",
        model_table["tenure_months"].mean()
    )

    print("\nMissing-value verification:")
    print(
        "Training:",
        check_no_missing_values(X_train_processed)
    )
    print(
        "Validation:",
        check_no_missing_values(X_validation_processed)
    )
    print(
        "Test:",
        check_no_missing_values(X_test_processed)
    )

    print("\nPreprocessing validation completed.")


if __name__ == "__main__":
    main()
