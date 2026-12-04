
from pathlib import Path
import pandas as pd

# Find the project root and raw data folder
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

# Load original raw datasets
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")


def audit_table(df, name):
    print("\n" + "=" * 65)
    print(f"RAW DATA AUDIT: {name}")
    print("=" * 65)

    print("\nShape (rows, columns):")
    print(df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    missing = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })
    print(missing.to_string())

    print("\nExact duplicate rows:")
    print(df.duplicated().sum())


# Audit both datasets
audit_table(subscribers, "SUBSCRIBERS")
audit_table(recharges, "RECHARGES")


# Additional checks required by the assessment
print("\n" + "=" * 65)
print("ASSESSMENT CHECKPOINTS")
print("=" * 65)

print("\nSUBSCRIBER CHECKS")
print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Blank ages:", subscribers["age"].isna().sum())

age = pd.to_numeric(subscribers["age"], errors="coerce")
print("Age outside 10-100:",
      ((age < 10) | (age > 100)).sum())

print("Blank payment modes:",
      subscribers["payment_mode"].isna().sum())

print("Distinct raw city spellings:",
      subscribers["city"].nunique())

print("Distinct raw auto_renew spellings:",
      subscribers["auto_renew"].nunique())

print("Blank next-cycle recharge:",
      subscribers["next_cycle_recharge_inr"].isna().sum())


print("\nRECHARGE CHECKS")
print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())

amount = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("Amounts that are not plain numbers:",
      (amount.isna() & recharges["amount_inr"].notna()).sum())

print("Distinct raw status spellings:",
      recharges["status"].nunique())

invalid_ids = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)
print("Recharge rows with unknown subscriber IDs:",
      invalid_ids.sum())
