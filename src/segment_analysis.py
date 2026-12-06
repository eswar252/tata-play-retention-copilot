
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Features required for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Evaluate K from 2 to 8
results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": round(inertia, 2),
        "Silhouette": round(silhouette, 3)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTER EVALUATION")
print("==========================")
print(results_df.to_string(index=False))

# Save evaluation results
results_df.to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)

print("\nSaved: outputs/kmeans_evaluation.csv")


# --------------------------------------------------
# Compare business profiles for K = 3, 4 and 5
# --------------------------------------------------

print("\nSEGMENT BUSINESS PROFILES")
print("=========================")

profile_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

for k in [3, 4, 5]:

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    # Create a temporary dataframe for profiling
    profile_df = df[profile_features + ["churned"]].copy()
    profile_df["segment_id"] = labels

    profile = profile_df.groupby("segment_id").agg(
        subscriber_count=("churned", "size"),
        avg_tenure=("tenure_months", "mean"),
        avg_weekly_hours=("hours_watched_per_week", "mean"),
        avg_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    ).reset_index()

    profile["churn_rate"] = (
        profile["churn_rate"] * 100
    ).round(2)

    print(f"\nPROFILES FOR K = {k}")
    print(profile.round(2).to_string(index=False))


# --------------------------------------------------
# Final K = 4 model, segment names and assignment
# --------------------------------------------------

import numpy as np

FINAL_K = 4

kmeans_final = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

final_labels = kmeans_final.fit_predict(X_scaled)

# Business names mapped to the actual cluster IDs
segment_names = {
    0: "Low-Engagement Value",
    1: "Loyal Mainstream",
    2: "Premium",
    3: "At-Risk"
}

# Create segment output for all subscribers
segments = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "segment_id": final_labels
})

segments["segment_name"] = segments["segment_id"].map(
    segment_names
)

# Save required output
segments.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nFINAL K=4 SEGMENT PROFILES")
print("=========================")

profile_df = df[
    ["tenure_months", "hours_watched_per_week",
     "monthly_recharge_inr", "churned"]
].copy()

profile_df["segment_id"] = final_labels
profile_df["segment_name"] = profile_df["segment_id"].map(
    segment_names
)

profile = profile_df.groupby(
    ["segment_id", "segment_name"]
).agg(
    subscriber_count=("churned", "size"),
    avg_tenure=("tenure_months", "mean"),
    avg_weekly_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

print(profile.round(2).to_string(index=False))

# --------------------------------------------------
# Manually assign a new subscriber
# --------------------------------------------------

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Scale using the same fitted scaler
new_scaled = scaler.transform(new_subscriber[features])

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans_final.cluster_centers_ - new_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER: MANUAL CENTROID DISTANCES")
print("=========================================")

for cluster_id, distance in enumerate(distances):
    print(
        f"Cluster {cluster_id} "
        f"({segment_names[cluster_id]}): "
        f"{distance:.4f}"
    )

nearest_cluster = int(np.argmin(distances))

# Verify using KMeans predict
predicted_cluster = int(
    kmeans_final.predict(new_scaled)[0]
)

print("\nManual nearest cluster:", nearest_cluster)
print("Manual segment name:", segment_names[nearest_cluster])
print("KMeans predicted cluster:", predicted_cluster)
print(
    "Manual and predict agree:",
    nearest_cluster == predicted_cluster
)

print("\nSaved: outputs/segments.csv")
print("Total subscriber records:", len(segments))

