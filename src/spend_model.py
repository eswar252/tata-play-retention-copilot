
import pandas as pd

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Required columns for correlation analysis
correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Calculate correlation matrix
correlation_matrix = df[correlation_features].corr()

print("\nCORRELATION MATRIX")
print("==================")
print(correlation_matrix.round(3).to_string())

# Identify every unique pair with absolute correlation > 0.9
print("\nCORRELATED FEATURE PAIRS (ABS CORRELATION > 0.9)")
print("================================================")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        col1 = correlation_features[i]
        col2 = correlation_features[j]
        corr = correlation_matrix.loc[col1, col2]

        if abs(corr) > 0.9:
            print(f"{col1} <-> {col2}: {corr:.3f}")


# --------------------------------------------------
# Spend prediction: Linear Regression, Ridge, Lasso
# --------------------------------------------------

import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Use only subscribers who did not churn
spend_df = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = spend_df[features]
y = spend_df[target]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nSPEND MODEL DATA SPLIT")
print("======================")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Alpha values for regularisation
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Linear Regression pipeline
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

# Ridge pipeline and grid search
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)
best_ridge = ridge_grid.best_estimator_

# Lasso pipeline and grid search
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)
best_lasso = lasso_grid.best_estimator_

# Evaluate models
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

print("\nSPEND MODEL RESULTS")
print("===================")

for name, model in models.items():
    predictions = model.predict(X_test)

    print(f"\n{name}")

    if name == "Ridge":
        print("Best alpha:", ridge_grid.best_params_["model__alpha"])
        print("Best CV R2:", round(ridge_grid.best_score_, 5))

    elif name == "Lasso":
        print("Best alpha:", lasso_grid.best_params_["model__alpha"])
        print("Best CV R2:", round(lasso_grid.best_score_, 5))

    print("Test R2:", round(r2_score(y_test, predictions), 5))
    print("Test MAE:", round(mean_absolute_error(y_test, predictions), 4))
    print("Test RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 4))

# Report exactly zero Lasso coefficients
lasso_coefficients = pd.Series(
    best_lasso.named_steps["model"].coef_,
    index=features
)

print("\nLASSO COEFFICIENTS")
print("==================")
print(lasso_coefficients.to_string())

print("\nFeatures with exactly zero coefficients:")
print(lasso_coefficients[lasso_coefficients == 0].index.tolist())


# ==========================================
# COEFFICIENT STABILITY EXPERIMENT
# ==========================================

linear_stability_coeffs = []
ridge_stability_coeffs = []

hours_index = features.index("hours_watched_per_week")

for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    linear_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_pipe.fit(X_sub, y_sub)
    ridge_pipe.fit(X_sub, y_sub)

    linear_coeff = linear_pipe.named_steps["model"].coef_[hours_index]
    ridge_coeff = ridge_pipe.named_steps["model"].coef_[hours_index]

    linear_stability_coeffs.append(linear_coeff)
    ridge_stability_coeffs.append(ridge_coeff)

print("\nCOEFFICIENT STABILITY")
print("=====================")
print("Linear Regression coefficients:", linear_stability_coeffs)
print("Ridge coefficients:", ridge_stability_coeffs)

print(
    "Linear Regression coefficient std:",
    np.std(linear_stability_coeffs, ddof=0)
)

print(
    "Ridge coefficient std:",
    np.std(ridge_stability_coeffs, ddof=0)
)


# ==========================================
# REVENUE AT RISK AND RETENTION PRIORITY
# ==========================================

# Load Part B test scores and Part C segments
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

# Get the 480 test subscribers from the cleaned dataset
test_subscribers = test_scores[["subscriber_id"]].merge(
    df,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge using the best Ridge model
test_subscribers["predicted_next_recharge_inr"] = (
    best_ridge.predict(test_subscribers[features])
)

# Combine churn probabilities, actual churn labels and segment names
priority = test_scores.merge(
    test_subscribers[
        ["subscriber_id", "predicted_next_recharge_inr"]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

priority = priority.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Calculate expected revenue at risk
priority["revenue_at_risk_inr"] = (
    priority["churn_probability"]
    * priority["predicted_next_recharge_inr"]
)

# Select the 15 highest-risk subscribers
priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Keep the exact required output columns
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save output
priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print("====================================")
print(priority.to_string(index=False))

print("\nREVENUE AT RISK SUMMARY")
print("=======================")
print("Top 15 revenue at risk (INR):",
      round(priority["revenue_at_risk_inr"].sum(), 2))

print("Actually churned subscribers in top 15:",
      int(priority["churned"].sum()))

print("Output saved: outputs/retention_priority.csv")
print("Rows:", len(priority))
print("Columns:", list(priority.columns))
