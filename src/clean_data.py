
from pathlib import Path
import pandas as pd
import shutil

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

CLEAN.mkdir(parents=True, exist_ok=True)

# Load raw data
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")

print("STARTING DATA CLEANING")

# --------------------------------------------------
# 1. CLEAN SUBSCRIBERS
# --------------------------------------------------

initial_sub_rows = len(subscribers)

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

print("Subscriber duplicates removed:",
      initial_sub_rows - len(subscribers))

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Standardise auto_renew values
def clean_auto_renew(value):
    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()

    if value in ["yes", "y", "true", "1", "on"]:
        return "Yes"
    if value in ["no", "n", "false", "0", "off"]:
        return "No"

    return pd.NA

subscribers["auto_renew"] = (
    subscribers["auto_renew"].apply(clean_auto_renew)
)

# Convert age to numeric and invalidate impossible values
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

invalid_age_count = invalid_age.sum()

subscribers.loc[invalid_age, "age"] = pd.NA

print("Invalid ages converted to missing:", invalid_age_count)
print("Missing ages after cleaning:", subscribers["age"].isna().sum())
print("Missing payment modes remaining:",
      subscribers["payment_mode"].isna().sum())

# --------------------------------------------------
# 2. CLEAN RECHARGES
# --------------------------------------------------

initial_recharge_rows = len(recharges)

# Remove exact duplicates
recharges = recharges.drop_duplicates().copy()

print("Recharge duplicates removed:",
      initial_recharge_rows - len(recharges))

# Remove recharges for unknown subscribers
valid_ids = set(subscribers["subscriber_id"])

unknown_mask = ~recharges["subscriber_id"].isin(valid_ids)
unknown_count = unknown_mask.sum()

recharges = recharges.loc[~unknown_mask].copy()

print("Unknown subscriber recharge rows removed:",
      unknown_count)

# Rebuild non-numeric recharge amounts using
# the subscriber's monthly recharge amount
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

numeric_amounts = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

rebuild_mask = numeric_amounts.isna()

rebuild_count = rebuild_mask.sum()

recharges["amount_inr"] = numeric_amounts

recharges.loc[rebuild_mask, "amount_inr"] = (
    recharges.loc[rebuild_mask, "subscriber_id"]
    .map(monthly_amounts)
)

print("Recharge amounts rebuilt:", rebuild_count)

# Standardise recharge status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# --------------------------------------------------
# 3. SAVE CLEAN DATA
# --------------------------------------------------

subscribers.to_csv(
    CLEAN / "subscribers.csv", index=False
)

recharges.to_csv(
    CLEAN / "recharges.csv", index=False
)

# Copy plans unchanged
shutil.copy2(
    RAW / "plans.csv",
    CLEAN / "plans.csv"
)

# --------------------------------------------------
# 4. CLEANING SUMMARY
# --------------------------------------------------

print("\nCLEANING SUMMARY")
print("------------------------------")

print("Clean subscribers:", len(subscribers))
print("Clean recharges:", len(recharges))

print("\nCity distribution:")
print(subscribers["city"].value_counts())

print("\nAuto renew distribution:")
print(subscribers["auto_renew"].value_counts())

print("\nRecharge status distribution:")
print(recharges["status"].value_counts())

print("\nTotal successful recharge amount:",
      recharges.loc[
          recharges["status"] == "success", "amount_inr"
      ].sum())

print("\nClean data saved successfully.")
