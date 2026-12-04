
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DB = ROOT / "data" / "tataplay.db"
SQL_FILE = ROOT / "sql" / "queries.sql"

# Read the SQL file
sql_text = SQL_FILE.read_text(encoding="utf-8")

# Separate the four SQL statements
queries = [
    q.strip()
    for q in sql_text.split(";")
    if q.strip()
]

with sqlite3.connect(DB) as conn:

    # Q1
    q1 = pd.read_sql_query(queries[0], conn)
    print("\n========== Q1: REVENUE BY PLAN ==========")
    print(q1.to_string(index=False))

    # Confirm one row using pandas groupby
    subscribers = pd.read_csv(
        ROOT / "data" / "clean" / "subscribers.csv"
    )
    recharges = pd.read_csv(
        ROOT / "data" / "clean" / "recharges.csv"
    )
    plans = pd.read_csv(
        ROOT / "data" / "clean" / "plans.csv"
    )

    merged = (
        recharges[recharges["status"] == "success"]
        .merge(subscribers[["subscriber_id", "plan_id"]],
               on="subscriber_id")
        .merge(plans[["plan_id", "plan_name"]],
               on="plan_id")
    )

    check = (
        merged.groupby("plan_name")["amount_inr"]
        .agg(total_revenue="sum", average_recharge="mean")
    )

    print("\nPandas groupby verification:")
    print(check.loc["Premium"])

    # Q2
    q2 = pd.read_sql_query(queries[1], conn)
    print("\n========== Q2: NEVER RECHARGED ==========")
    print("Subscribers:", len(q2))
    print("Zero-tenure subscribers:",
          (q2["tenure_months"] == 0).sum())

    # Q3
    q3 = pd.read_sql_query(queries[2], conn)
    print("\n========== Q3: CITY RANKINGS ==========")

    print("\nSubscribers with RANK = 1 per city:")
    print(
        q3[q3["rank_value"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
    )

    print("\nFirst four Kolkata subscribers:")
    print(
        q3[q3["city"] == "Kolkata"]
        .head(4)
        .to_string(index=False)
    )

    # Q4
    q4 = pd.read_sql_query(queries[3], conn)
    print("\n========== Q4: RUNNING TOTAL ==========")
    print(q4.to_string(index=False))

print("\nAll four SQL queries executed successfully.")
