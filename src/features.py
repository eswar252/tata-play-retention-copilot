
"""Build the Part B modelling table and reproducible data splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

# Prediction cutoff
CUTOFF_DATE = pd.Timestamp("2026-03-31")
SIX_MONTH_START = pd.Timestamp("2025-10-01")

# Approved model features
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# These columns are unavailable at prediction time.
LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]

TARGET_COLUMN = "churned"
ID_COLUMN = "subscriber_id"


def build_modelling_table():
    """Build subscriber features using recharge history up to 2026-03-31."""

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        CLEAN_DIR / "recharges.csv"
    )

    
    # These features are calculated from recharge history below.
    derived_features = [
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
    ]

    required_subscriber_columns = (
        [ID_COLUMN, TARGET_COLUMN]
        + [
            col for col in FEATURE_COLUMNS
            if col not in derived_features
        ]
        + LEAKAGE_COLUMNS
    )


    missing_columns = [
        col for col in required_subscriber_columns
        if col not in subscribers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing subscriber columns: {missing_columns}"
        )

    required_recharge_columns = [
        "subscriber_id",
        "recharge_date",
        "status",
    ]

    missing_recharge_columns = [
        col for col in required_recharge_columns
        if col not in recharges.columns
    ]

    if missing_recharge_columns:
        raise ValueError(
            f"Missing recharge columns: {missing_recharge_columns}"
        )

    if subscribers[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate subscriber IDs found.")

    # Parse recharge dates and standardise status for filtering.
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status_clean"] = (
        recharges["status"].astype("string").str.strip().str.lower()
    )

    # Only use recharge records known by the prediction cutoff.
    available_recharges = recharges[
        recharges["recharge_date"].notna()
        & (recharges["recharge_date"] <= CUTOFF_DATE)
    ].copy()

    # Six-month window: 2025-10-01 through 2026-03-31.
    six_month_recharges = available_recharges[
        available_recharges["recharge_date"] >= SIX_MONTH_START
    ].copy()

    successful = six_month_recharges[
        six_month_recharges["status_clean"] == "success"
    ]

    failed = six_month_recharges[
        six_month_recharges["status_clean"] == "failed"
    ]

    # Count successful and failed recharges per subscriber.
    success_counts = (
        successful.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        failed.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Last successful recharge on or before the cutoff.
    all_successful = available_recharges[
        available_recharges["status_clean"] == "success"
    ]

    last_success = (
        all_successful.groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    # Join recharge features to subscribers.
    model_table = subscribers.copy()

    model_table = model_table.join(
        success_counts,
        on="subscriber_id"
    )

    model_table = model_table.join(
        failed_counts,
        on="subscriber_id"
    )

    model_table = model_table.join(
        last_success,
        on="subscriber_id"
    )

    # No recharge rows means zero counts.
    model_table["n_success_6m"] = (
        model_table["n_success_6m"].fillna(0).astype(int)
    )

    model_table["n_failed_6m"] = (
        model_table["n_failed_6m"].fillna(0).astype(int)
    )

    # Keep missing recency as missing; do not impute here.
    model_table["recency_days"] = (
        CUTOFF_DATE - model_table["last_success_date"]
    ).dt.days

    model_table = model_table.drop(
        columns=["last_success_date"]
    )

    return model_table


def make_data_splits(model_table):
    """Create stratified train, validation and test sets."""

    X = model_table[FEATURE_COLUMNS].copy()
    y = model_table[TARGET_COLUMN].astype(int).copy()
    subscriber_ids = model_table[ID_COLUMN].copy()

    # First hold out 20% as the final test set.
    (
        X_development,
        X_test,
        y_development,
        y_test,
        ids_development,
        ids_test,
    ) = train_test_split(
        X,
        y,
        subscriber_ids,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    # Split the remaining 80% into 75% train and 25% validation.
    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        ids_train,
        ids_validation,
    ) = train_test_split(
        X_development,
        y_development,
        ids_development,
        test_size=0.25,
        stratify=y_development,
        random_state=42,
    )

    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
        "ids_train": ids_train,
        "ids_validation": ids_validation,
        "ids_test": ids_test,
    }


def main():
    """Build the modelling table and print assessment checkpoints."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    print("\nPART B — MODELLING DATA CHECKS")
    print("=" * 45)

    print("Subscribers:", len(model_table))
    print("Churners:", int(model_table[TARGET_COLUMN].sum()))
    print(
        "Churn percentage:",
        round(model_table[TARGET_COLUMN].mean() * 100, 2),
        "%"
    )

    print("\nNumeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Total approved features:", len(FEATURE_COLUMNS))

    print(
        "\nMissing recency_days:",
        int(model_table["recency_days"].isna().sum())
    )

    print("\nDATA SPLIT")
    for name in ["train", "validation", "test"]:
        y = splits[f"y_{name}"]
        print(
            f"{name.title()}: rows={len(y)}, "
            f"churners={int(y.sum())}"
        )

    print("\nLeakage columns excluded from normal features:")
    print(LEAKAGE_COLUMNS)

    print("\nFeature building and splitting completed.")


if __name__ == "__main__":
    main()
