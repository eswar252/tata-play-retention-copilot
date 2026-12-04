
from pathlib import Path
import sqlite3
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"

# Read clean CSV files
subscribers = pd.read_csv(CLEAN / "subscribers.csv")
recharges = pd.read_csv(CLEAN / "recharges.csv")
plans = pd.read_csv(CLEAN / "plans.csv")

# Create SQLite database
with sqlite3.connect(DB_PATH) as conn:

    subscribers.to_sql(
        "subscribers", conn,
        if_exists="replace", index=False
    )

    recharges.to_sql(
        "recharges", conn,
        if_exists="replace", index=False
    )

    plans.to_sql(
        "plans", conn,
        if_exists="replace", index=False
    )

    # Verify tables and row counts
    cursor = conn.cursor()

    print("DATABASE CREATED:", DB_PATH)

    for table in ["subscribers", "recharges", "plans"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        print(f"{table}: {count} rows")

    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )
    print("\nTables:", cursor.fetchall())

print("\nDatabase creation completed.")
