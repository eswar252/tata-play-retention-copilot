
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"

sub = pd.read_csv(CLEAN / "subscribers.csv")
rech = pd.read_csv(CLEAN / "recharges.csv")

print("SUBSCRIBER VALIDATION")
print("Rows:", len(sub))
print("Missing age:", sub["age"].isna().sum())
print("Missing payment mode:", sub["payment_mode"].isna().sum())
print("Churned subscribers:", sub["churned"].sum())

print("\nCITY DISTRIBUTION")
print(sub["city"].value_counts().sort_index())

print("\nRECHARGE VALIDATION")
print("Rows:", len(rech))
print("Missing amounts:", rech["amount_inr"].isna().sum())
print("Status counts:")
print(rech["status"].value_counts())

print("\nPlans file exists:",
      (CLEAN / "plans.csv").exists())
