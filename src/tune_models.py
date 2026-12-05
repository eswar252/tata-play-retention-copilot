
"""Tune Logistic Regression and Random Forest using training data only."""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from features import build_modelling_table, make_data_splits
from preprocessing import build_preprocessor


def make_pipeline(classifier):
    """Create a pipeline with preprocessing and the supplied classifier."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def run_grid_search(name, pipeline, parameter_grid, X_train, y_train, cv):
    """Run five-fold grid search and report the best F1 score and parameters."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=False,
    )

    search.fit(X_train, y_train)

    best_index = search.best_index_
    mean_f1 = search.cv_results_["mean_test_score"][best_index]
    std_f1 = search.cv_results_["std_test_score"][best_index]

    print(f"\n{name}")
    print("=" * 55)
    print(f"Parameter combinations: {len(search.cv_results_['params'])}")
    print(f"Total cross-validation fits: {len(search.cv_results_['params']) * cv.get_n_splits()}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best mean CV F1: {mean_f1:.3f}")
    print(f"Standard deviation: {std_f1:.3f}")

    return search


def main():
    """Run both required hyperparameter searches on training data only."""

    model_table = build_modelling_table()
    splits = make_data_splits(model_table)

    # Only training rows are used for GridSearchCV.
    X_train = splits["X_train"]
    y_train = splits["y_train"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    print("=" * 55)
    print("PART B — HYPERPARAMETER TUNING")
    print("=" * 55)
    print(f"Training rows: {len(X_train)}")
    print("Cross-validation: 5-fold StratifiedKFold")
    print("Scoring metric: churn-class F1")

    # 1. Logistic Regression grid search.
    logistic_pipeline = make_pipeline(
        LogisticRegression(max_iter=1000)
    )

    logistic_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_search = run_grid_search(
        "LOGISTIC REGRESSION GRID SEARCH",
        logistic_pipeline,
        logistic_grid,
        X_train,
        y_train,
        cv,
    )

    # 2. Random Forest grid search.
    forest_pipeline = make_pipeline(
        RandomForestClassifier(random_state=42)
    )

    forest_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    }

    forest_search = run_grid_search(
        "RANDOM FOREST GRID SEARCH",
        forest_pipeline,
        forest_grid,
        X_train,
        y_train,
        cv,
    )

    print("\nGRID SEARCH SUMMARY")
    print("=" * 55)
    print(f"Logistic Regression best CV F1: {logistic_search.best_score_:.3f}")
    print(f"Random Forest best CV F1:      {forest_search.best_score_:.3f}")
    print("\nHyperparameter tuning completed.")


if __name__ == "__main__":
    main()
