# Tata Play Subscriber Retention & Support Copilot

## Overview

## Reproduce

## Part A — Data Foundation

### 1. Data generation and audit

The supplied `generate_data.py` script generates the synthetic subscriber, recharge, plan, ticket and policy datasets. The supplied `generate_data.py` and `mock_llm.py` files were retained unmodified.

**Raw data audit**

| Audit item | Subscribers | Recharges |
|---|---:|---:|
| Raw rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Relevant missing values | 99 blank ages; 116 blank payment modes; 516 blank next-cycle recharge amounts | — |
| Other quality issues | 6 ages outside 10–100; 22 raw city spellings; 6 raw auto-renew spellings | 366 non-numeric recharge amounts; 6 raw status spellings; 10 rows with unknown subscriber IDs |

**Raw subscribers table**

Shape: **2,415 rows × 17 columns**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

**Raw recharges table**

Shape: **13,055 rows × 6 columns**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

**Additional raw data quality checks**

| Check | Subscribers | Recharges |
|---|---:|---:|
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Blank age values | 99 | — |
| Ages outside 10–100 | 6 | — |
| Blank payment modes | 116 | — |
| Distinct raw city spellings | 22 | — |
| Distinct raw auto-renew spellings | 6 | — |
| Blank next-cycle recharge values | 516 | — |
| Non-numeric recharge amounts | — | 366 |
| Distinct raw status spellings | — | 6 |
| Unknown subscriber IDs | — | 10 |

All missing percentages are calculated against the respective raw table row counts. The recharge amount column is stored as text, so non-numeric values were identified separately rather than as missing values.

### 2. Subscriber data cleaning

The subscriber table was cleaned using pandas.

Cleaning rules:
- Removed 15 exact duplicate rows, leaving 2,400 subscribers.
- Standardised city names by trimming spaces, ignoring case and mapping Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad.
- Standardised `auto_renew` values to `Yes` and `No`.
- Converted ages outside the 10–100 range to missing values.
- Preserved missing values in `age` and `payment_mode`; no imputation was performed in Part A.

**Clean subscriber distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

| Auto-renew status | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

After cleaning, 104 age values and 114 payment-mode values remained missing. The dataset contained 514 churned subscribers, representing 21.42%.

### 3. Recharge data cleaning

The recharge table was cleaned using the following rules:

- Removed 60 exact duplicate rows.
- Removed 10 rows whose subscriber IDs did not exist in the subscriber table, leaving 12,985 rows.
- Standardised recharge status values to lowercase.
- Converted `amount_inr` to numeric values.
- Rebuilt 364 non-numeric recharge amounts using the corresponding subscriber's `monthly_recharge_inr`.
- Parsed `recharge_date` as a date.
- Preserved the distinction between successful, failed and pending recharges.

**Clean recharge status distribution**

| Status | Rows |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| **Total** | **12,985** |

Total successful recharge amount: **INR 6,457,573**.

The plans table was copied unchanged to the clean data directory.

### 4. SQLite database

The three clean tables were stored in `data/tataplay.db` using SQLite:

- `subscribers`
- `recharges`
- `plans`

The SQL queries are maintained in `sql/queries.sql`.

### 5. SQL analysis

**Q1 — Revenue by plan**

Successful recharge transactions were joined with subscribers and plans. Revenue, average recharge amount and distinct subscriber count were calculated for each plan.

| Plan | Revenue (INR) | Average recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 — Subscribers who never successfully recharged**

A `LEFT JOIN` identified 76 subscribers who had never made a successful recharge. Of these, 68 had zero months of tenure.

An `INNER JOIN` would exclude subscribers without matching successful recharge records. Therefore, it would silently hide these 76 subscribers from the result.

**Q3 — Ranking subscribers within each city**

The query compares `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()` using successful recharge totals.

| City | Subscribers with RANK() = 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber | Total recharge (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` is appropriate when identifying all subscribers tied for the top spending position. `ROW_NUMBER()` would arbitrarily retain only one subscriber in a tie, while `DENSE_RANK()` assigns consecutive ranks and does not preserve the skipped rank after a tie.

**Q4 — Running recharge total**

For subscriber `TP00010`, five successful recharge transactions were ordered by `recharge_date` and `recharge_id`. The SQL window function `SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)` calculated the cumulative running total.

| Subscriber ID | Recharge ID | Recharge date | Amount (INR) | Running total (INR) |
|---|---|---|---:|---:|
| TP00010 | R000053 | 2025-10-15 | 498 | 498 |
| TP00010 | R000055 | 2025-12-15 | 498 | 996 |
| TP00010 | R000056 | 2026-01-15 | 498 | 1,494 |
| TP00010 | R000057 | 2026-02-15 | 498 | 1,992 |
| TP00010 | R000058 | 2026-03-13 | 498 | 2,490 |

The final cumulative recharge amount is **INR 2,490**.

### 6. Part A data-quality decision

No missing values were filled during Part A. Missing values were preserved because imputation belongs inside the Part B modelling pipeline, after the train/validation/test split. This prevents information from validation or test data from influencing the learned imputation values.


## Part B — Churn Prediction

### 1. Problem framing

The objective is to predict which subscribers will cancel in April 2026 so that the retention team can take proactive action.

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether a subscriber should receive a retention offer. |
| Who acts on the prediction? | The retention desk, which prioritises subscribers predicted to churn. |
| Target column | `churned` |
| Target type | Binary categorical target: 1 = churned, 0 = stayed. |
| Cost of a false negative | INR 1,200 for missing a subscriber who leaves. |
| Cost of a false positive | INR 300 for offering a deal to a subscriber who would have stayed. |

Class balance: 514 of 2,400 subscribers churned (21.42%); 1,886 subscribers stayed (78.58%).

### 2. Feature engineering and data splitting

The modelling table was built from the cleaned subscriber and recharge data using information available on or before 31 March 2026.

Three recharge features were calculated over the six-month period from 1 October 2025 to 31 March 2026:

- `n_success_6m`: Number of successful recharges.
- `n_failed_6m`: Number of failed recharges.
- `recency_days`: Days between 31 March 2026 and the last successful recharge.

Subscribers without recharge records received zero for both recharge counts. Recency remained missing when no successful recharge existed. There were 76 missing recency values.

**Model features**

- Numeric (12): `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
- Categorical (4): `city`, `plan_id`, `payment_mode`, `auto_renew`.
- Total approved features: 16.

**Data split**

| Dataset | Rows | Churners | Purpose |
|---|---:|---:|---|
| Training | 1,440 | 308 | Fit preprocessing and models. |
| Validation | 480 | 103 | Compare models, tune hyperparameters and select alert thresholds. |
| Test | 480 | 103 | Final evaluation after model and threshold decisions are fixed. |

The split used stratification and `random_state=42`. First, 20% was held out for testing; then 25% of the remaining data was held out for validation.

### 3. Data leakage experiment

Two columns were excluded from the approved model features because they are not available at prediction time:

- `closure_request_logged`: Recorded while the subscriber is leaving, during the label window.
- `next_cycle_recharge_inr`: Known only after the next recharge cycle completes.

A Random Forest with 100 estimators and `random_state=42` was used for the leakage experiment.

| Experiment | Validation accuracy | Churn F1 |
|---|---:|---:|
| Without leakage columns | 0.823 | 0.514 |
| With leakage columns | 0.983 | 0.961 |

The apparently excellent score with leakage is misleading because the model uses information that would not exist when the retention team needs to make its decision. Such a model cannot be deployed reliably for advance churn prediction.

### 4. Preprocessing

A `ColumnTransformer` was used inside every modelling pipeline.

| Feature type | Preprocessing |
|---|---|
| Numeric | Median imputation followed by StandardScaler. |
| Categorical | Most-frequent imputation followed by OneHotEncoder with `handle_unknown="ignore"`. |

The preprocessor was fitted only on training rows.

| Check | Result |
|---|---:|
| Output feature columns | 31 |
| Learned median age | 38.0 |
| Training scaler mean for tenure | 22.6528 |
| Full-data mean tenure | 22.46 |
| Missing values after transformation | None in train, validation or test |

The training scaler mean differs from the full-data mean because preprocessing statistics were learned from training data only, avoiding information leakage from validation and test rows.

### 5. Baseline, simple models and overfitting

**Validation results**

| Model | Training accuracy | Validation accuracy | Precision | Recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | — | 0.785 | — | — | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The majority baseline always predicts that a subscriber stays.

**Decision Tree depth experiment**

| Maximum depth | Training accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 was highest at depth 6. As tree depth increases, training accuracy rises while validation F1 declines after depth 6. This widening gap indicates overfitting: a greedy decision tree makes locally optimal splits and can learn patterns specific to training data rather than generalising to unseen subscribers.

### 6. Hyperparameter tuning

Both models were tuned using training rows only, with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(scoring="f1")`.

**Logistic Regression grid**

`C = {0.01, 0.1, 1, 10, 100}`

**Random Forest grid**

- `n_estimators = {50, 100, 150}`
- `max_depth = {3, 4, 5, 6, 8}`
- `max_features = {3, 4, 5}`

| Model | Combinations | CV fits | Best parameters | Mean CV F1 | Standard deviation |
|---|---:|---:|---|---:|---:|
| Logistic Regression | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random Forest | 45 | 225 | n_estimators = 100, max_depth = 8, max_features = 5 | 0.439 | 0.061 |

Logistic Regression achieved a higher mean cross-validation F1 and lower variation across folds. Its performance was therefore more consistent across the five folds.

### 7. Cost-based threshold selection

The business cost was calculated as:

`Total cost = (False Negatives × INR 1,200) + (False Positives × INR 300)`

Thresholds from 0.10 to 0.90, in increments of 0.05, were evaluated using validation probabilities only.

| Model | Selected threshold | False negatives | False positives | Minimum validation cost |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 19 | 112 | INR 56,400 |
| Random Forest | 0.30 | 27 | 69 | INR 53,100 |

Random Forest was selected because it had the lower validation cost. The selected thresholds were fixed before evaluating the test set.

### 8. Final test-set evaluation

The test set was used only after model tuning and threshold selection were completed.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| True negatives (TN) | 275 | 310 |
| False positives (FP) | 102 | 67 |
| False negatives (FN) | 17 | 29 |
| True positives (TP) | 86 | 74 |
| Accuracy | 0.752 | 0.800 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 | 0.591 | 0.607 |
| Total business cost | INR 51,000 | INR 54,900 |

**Business policy comparison**

| Policy | Test-set cost |
|---|---:|
| No action | INR 123,600 |
| Offer everybody | INR 113,100 |
| Logistic Regression | INR 51,000 |
| Random Forest | INR 54,900 |

Random Forest remained the selected model because it had the lower validation cost, even though Logistic Regression had a lower cost on this particular test set. Selecting a model based on test performance would introduce test-set selection bias.

The selected Random Forest passed all required test-set acceptance criteria:

- Test cost INR 54,900, below the maximum allowed INR 74,160.
- Recall of 0.718, above the minimum of 0.55.
- F1 of 0.607, above the minimum of 0.50.

### 9. Model interpretation

**Top five Random Forest features**

| Feature | Importance |
|---|---:|
| `numeric__support_calls_90d` | 0.196122 |
| `numeric__recency_days` | 0.090646 |
| `numeric__tenure_months` | 0.081846 |
| `numeric__n_success_6m` | 0.078591 |
| `numeric__hd_hours_per_week` | 0.066802 |

The number of recent support calls was the most important feature. Frequent support calls may indicate unresolved service problems and a need for proactive retention attention. Recharge recency and subscriber tenure were also important.

**Logistic Regression coefficient signs**

| Feature | Coefficient | Interpretation |
|---|---:|---|
| `numeric__support_calls_90d` | +1.074682 | More support calls are associated with higher churn likelihood. |
| `numeric__tenure_months` | -0.511159 | Longer tenure is associated with lower churn likelihood. |
| `numeric__n_failed_6m` | +0.211074 | More failed recharges are associated with higher churn likelihood. |

These coefficients describe model associations and should not be interpreted as proof of causation.

### 10. Saved model and output files

The selected Random Forest pipeline was saved using joblib:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

The saved pipeline was reloaded and verified. Both the original and reloaded model produced exactly matching test probabilities and threshold-based predictions.

The test score file contains 480 rows and these columns:

- `subscriber_id`
- `churn_probability`
- `churned`

The `churned` column contains the actual test labels, while `churn_probability` contains the model's predicted churn probability.

**Leakage prevention summary:** The imputer, scaler and encoder were fitted using training rows only. Cross-validation and hyperparameter tuning used training rows only. Model comparison and threshold selection used validation rows. The test set was used only for final evaluation and generation of test scores, after model and threshold decisions were fixed.

## Part C — Segments, Spend Model and Revenue at Risk

### 1. KMeans clustering

KMeans clustering was performed on all 2,400 cleaned subscribers using three features:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

The three features were standardized using StandardScaler before clustering.

KMeans was evaluated for K values from 2 to 8, using n_init=10 and random_state=42. Inertia and silhouette scores were calculated.

| K | Inertia | Silhouette |
|---|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

K=2 produced the highest silhouette score, while K=8 produced the lowest inertia. Inertia naturally decreases as the number of clusters increases, so the lowest inertia alone does not determine the best K.

K=4 was selected because it provided useful business interpretability and a practical balance between cluster separation and segmentation detail.

The evaluation results are saved in `outputs/kmeans_evaluation.csv`.

### 2. Segment profiles and business interpretation

The final K=4 model produced the following profiles:

| Segment ID | Segment Name | Subscribers | Mean Tenure (months) | Mean Weekly Viewing Hours | Mean Monthly Recharge (INR) | Churn Rate |
|---|---|---:|---:|---:|---:|---:|
| 0 | Low-Engagement Value | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Loyal Mainstream | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Business interpretation:

- **Low-Engagement Value:** Subscribers with low viewing hours and lower monthly recharge. Targeted content recommendations and engagement campaigns may improve usage.
- **Loyal Mainstream:** Longer-tenure subscribers with moderate viewing and recharge. Maintain service quality and encourage suitable add-on adoption.
- **Premium:** High viewing hours, high recharge value and relatively low churn. Prioritize premium service experience and loyalty benefits.
- **At-Risk:** Shorter-tenure subscribers with the highest churn rate. Prioritize onboarding, support follow-up and targeted retention offers.

Cluster IDs are arbitrary KMeans labels and do not represent a ranking.

Churn labels were used only to describe the resulting segments, not as clustering input.

The segment assignments for all 2,400 subscribers are saved in `outputs/segments.csv`, with columns `subscriber_id`, `segment_id` and `segment_name`.

### 3. New subscriber assignment

A hypothetical new subscriber was evaluated using:

- Tenure: 4 months
- Weekly viewing: 15 hours
- Monthly recharge: INR 520

The subscriber's features were standardized using the fitted KMeans scaler. Euclidean distances to the four cluster centroids were calculated.

| Segment | Distance |
|---|---:|
| Low-Engagement Value | 1.7083 |
| Loyal Mainstream | 2.0937 |
| Premium | 3.1170 |
| At-Risk | 0.1529 |

The nearest centroid was At-Risk (cluster 3). The result was verified against the KMeans predict method, which also assigned cluster 3.

### 4. Viewing-feature correlation analysis

A correlation matrix was calculated for:

- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched

The following five pairs had absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

The high correlations indicate multicollinearity among viewing-related variables.

### 5. Next-cycle recharge prediction

Only subscribers with `churned = 0` were used to train the spend prediction models.

The target variable was `next_cycle_recharge_inr`.

Seven input features were used:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

The data was split using test_size=0.2 and random_state=42:

- Training rows: 1,508
- Testing rows: 378

StandardScaler was used in pipelines for Linear Regression, Ridge and Lasso.

Ridge and Lasso were tuned using five-fold cross-validation with the alpha values 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30 and 100.

Model results:

| Model | Best Alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.99411 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.99412 | 0.99303 | 20.1135 | 24.6488 |

Lasso reduced the following coefficients to exactly zero:

- tenure_months
- hours_watched_per_week
- channels_watched

The best Ridge model (alpha=0.01) was selected for the revenue-at-risk calculation.

### 6. Coefficient stability experiment

Coefficient stability was tested using five different 80% samples of the training data, with random_state values 0 to 4.

The standardized coefficient for `hours_watched_per_week` was recorded for Linear Regression and Ridge with alpha=30.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge produced a lower coefficient standard deviation, indicating more stable coefficients across the five samples.

This demonstrates how regularization can reduce coefficient sensitivity when predictors are highly correlated.

### 7. Revenue at risk and retention priority

The saved Part B Random Forest churn probabilities were combined with next-cycle recharge predictions from the best Ridge model.

Revenue at risk was calculated as:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The analysis was performed for the 480 Part B test subscribers. The 15 subscribers with the highest calculated revenue at risk were selected.

Results:

- Top 15 revenue at risk: INR 8,716.53
- Actually churned subscribers among the top 15: 12
- Required minimum actually churned subscribers: 9

The acceptance requirement was satisfied.

The results were saved in `outputs/retention_priority.csv` with the required columns:

- subscriber_id
- churn_probability
- predicted_next_recharge_inr
- revenue_at_risk_inr
- segment_name
- churned

This ranking is a retrospective illustration because actual churn outcomes from the test set are included. In a live deployment, actual future churn outcomes would not be available when prioritizing subscribers.



## Part D — Support Copilot

## Limitations and Next Steps