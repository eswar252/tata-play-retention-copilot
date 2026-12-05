
"""Train and compare baseline and simple churn-classification models."""

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from features import build_modelling_table, make_data_splits
from preprocessing import build_preprocessor


def make_pipeline(classifier):
    """Create a modelling pipeline with a fresh preprocessing transformer."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    """Fit a model and print its training accuracy and validation metrics."""
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    print(f"\n{name}")
    print("-" * 45)
    print(f"Training accuracy:   {accuracy_score(y_train, train_predictions):.3f}")
    print(f"Validation accuracy: {accuracy_score(y_val, val_predictions):.3f}")
    print(f"Validation precision: {precision_score(y_val, val_predictions, zero_division=0):.3f}")
    print(f"Validation recall:    {recall_score(y_val, val_predictions, zero_division=0):.3f}")
    print(f"Validation churn F1:  {f1_score(y_val, val_predictions, zero_division=0):.3f}")

    return model


def main():
    """Run the baseline, simple models and decision-tree depth experiment."""

    # Build the modelling table and reproduce the established data splits.
    model_table = build_modelling_table()
    splits = make_data_splits(model_table)
    

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_validation"]
    y_val = splits["y_validation"]

    print("=" * 55)
    print("PART B — BASELINE AND SIMPLE MODEL COMPARISON")
    print("=" * 55)

    # 1. Majority-class baseline: always predicts the most common class.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_val)

    print("\n1. MAJORITY-CLASS BASELINE")
    print("-" * 45)
    print(f"Validation accuracy: {accuracy_score(y_val, baseline_predictions):.3f}")
    print(f"Validation churn F1:  {f1_score(y_val, baseline_predictions, zero_division=0):.3f}")

    # 2. Logistic Regression.
    logistic_model = make_pipeline(
        LogisticRegression(max_iter=1000)
    )
    evaluate_model(
        "2. LOGISTIC REGRESSION",
        logistic_model,
        X_train, y_train, X_val, y_val
    )

    # 3. Unrestricted Decision Tree.
    tree_model = make_pipeline(
        DecisionTreeClassifier(random_state=42)
    )
    evaluate_model(
        "3. UNRESTRICTED DECISION TREE",
        tree_model,
        X_train, y_train, X_val, y_val
    )

    # 4. Default Random Forest with the specified number of trees.
    forest_model = make_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
    evaluate_model(
        "4. RANDOM FOREST",
        forest_model,
        X_train, y_train, X_val, y_val
    )

    # 5. Decision Tree depth experiment: depths 1 through 10.
    print("\n5. DECISION TREE MAX-DEPTH EXPERIMENT")
    print("-" * 55)
    print(f"{'Max depth':<15}{'Train accuracy':<20}{'Validation F1'}")

    for depth in range(1, 11):
        depth_model = make_pipeline(
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            )
        )

        depth_model.fit(X_train, y_train)

        train_predictions = depth_model.predict(X_train)
        val_predictions = depth_model.predict(X_val)

        train_accuracy = accuracy_score(y_train, train_predictions)
        val_f1 = f1_score(y_val, val_predictions, zero_division=0)

        print(f"{depth:<15}{train_accuracy:<20.3f}{val_f1:.3f}")

    print("\nModel comparison completed.")


if __name__ == "__main__":
    main()
