"""Generate validated retention briefs for the 15 highest-priority subscribers."""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from langchain_core.output_parsers import PydanticOutputParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Make both project root and src available for imports.
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import (  # noqa: E402
    build_modelling_table,
    FEATURE_COLUMNS,
    CUTOFF_DATE,
    SIX_MONTH_START,
)
from llm_client import call_llm  # noqa: E402
from policy_rag import build_vector_store, retrieve  # noqa: E402


class RetentionBrief(BaseModel):
    """Validated structure for one subscriber retention recommendation."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_sql_facts(subscriber_ids):
    """Retrieve tenure and six-month failed recharge counts from SQLite."""

    placeholders = ",".join("?" for _ in subscriber_ids)

    query = f"""
        SELECT
            s.subscriber_id,
            s.tenure_months,
            COALESCE(
                SUM(
                    CASE
                        WHEN LOWER(TRIM(r.status)) = 'failed'
                         AND DATE(r.recharge_date) BETWEEN ? AND ?
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id IN ({placeholders})
        GROUP BY s.subscriber_id, s.tenure_months
    """

    with sqlite3.connect(PROJECT_ROOT / "data" / "tataplay.db") as conn:
        result = pd.read_sql_query(
            query,
            conn,
            params=[
                SIX_MONTH_START.strftime("%Y-%m-%d"),
                CUTOFF_DATE.strftime("%Y-%m-%d"),
                *subscriber_ids,
            ],
        )

    return result.set_index("subscriber_id")


def risk_band(probability):
    """Convert a churn probability into its defined risk band."""

    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def generate_brief(facts, policy_context):
    """Call the mock LLM and validate its response, retrying validation failures."""

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)

    system_message = (
        "RETENTION BRIEF\n"
        "Generate one JSON object only. Do not include Markdown or explanations.\n"
        "Use only the supplied policy context. Do not invent policy rules.\n"
        "The policy_source must be the exact policy filename supporting the action.\n"
        "If no supporting policy is present, state that no supporting policy was found.\n"
        + parser.get_format_instructions()
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {int(facts['tenure_months'])}\n"
        f"failed_recharges_6m: {int(facts['failed_recharges_6m'])}\n"
        f"segment: {facts['segment']}\n\n"
        "POLICY CONTEXT:\n"
        + "\n\n".join(
            f"[{item['source']}]\n{item['text']}"
            for item in policy_context
        )
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    valid_sources = {
        path.name for path in (PROJECT_ROOT / "data" / "policies").glob("*.txt")
    }

    last_error = None

    for attempt in range(1, 4):
        response = call_llm(messages, temperature=0.0, max_tokens=300)

        try:
            brief = parser.parse(response)

            if brief.subscriber_id != facts["subscriber_id"]:
                raise ValueError("Returned subscriber_id does not match the input.")

            if brief.risk_band != facts["risk_band"]:
                raise ValueError("Returned risk_band does not match the input.")

            if brief.policy_source not in valid_sources:
                raise ValueError("Returned policy_source is not a valid policy filename.")

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Retention recommendation must cite retention_offers_policy.txt.")

            return {
                "status": "valid",
                "attempts": attempt,
                "brief": brief.model_dump(),
            }

        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": response})
            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {last_error}. Return corrected JSON only.",
            })

    return {
        "status": "manual_review",
        "attempts": 3,
        "brief": None,
        "error": last_error,
    }


def main():
    """Build subscriber facts, retrieve policies, generate briefs and save JSONL."""

    priority = pd.read_csv(PROJECT_ROOT / "outputs" / "retention_priority.csv")
    segments = pd.read_csv(PROJECT_ROOT / "outputs" / "segments.csv")

    subscriber_ids = priority["subscriber_id"].astype(str).tolist()

    # SQL facts are independently checked against the shared Part B feature builder.
    sql_facts = get_sql_facts(subscriber_ids)
    modelling_table = build_modelling_table().set_index("subscriber_id")

    model = joblib.load(PROJECT_ROOT / "outputs" / "churn_model.joblib")
    client, collection = build_vector_store()

    output_path = PROJECT_ROOT / "outputs" / "retention_briefs.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    with output_path.open("w", encoding="utf-8") as output_file:
        for _, priority_row in priority.iterrows():
            subscriber_id = str(priority_row["subscriber_id"])

            sql_row = sql_facts.loc[subscriber_id]
            feature_row = modelling_table.loc[subscriber_id]

            tenure = int(sql_row["tenure_months"])
            failed_count = int(sql_row["n_failed_6m"])

            # Check SQL facts against the shared Part B feature-building logic.
            assert tenure == int(feature_row["tenure_months"])
            assert failed_count == int(feature_row["n_failed_6m"])

            # Convert missing values to numpy NaN before model scoring.
            model_input = pd.DataFrame(
                [feature_row[FEATURE_COLUMNS].to_dict()],
                columns=FEATURE_COLUMNS,
            ).replace({None: np.nan})

            rescored_probability = float(model.predict_proba(model_input)[0, 1])
            saved_probability = float(priority_row["churn_probability"])

            assert round(rescored_probability, 4) == round(saved_probability, 4), (
                f"Probability mismatch for {subscriber_id}: "
                f"saved={saved_probability}, rescored={rescored_probability}"
            )

            band = risk_band(saved_probability)

            segment_match = segments.loc[
                segments["subscriber_id"].astype(str) == subscriber_id,
                "segment_name",
            ]

            if len(segment_match) != 1:
                raise ValueError(f"Expected one segment for {subscriber_id}")

            segment = str(segment_match.iloc[0])

            query = (
                f"retention offer for a {band} risk subscriber with "
                f"{tenure} months tenure and {failed_count} failed recharges"
            )

            retrieved = retrieve(query, collection, k=3)

            facts = {
                "subscriber_id": subscriber_id,
                "risk_band": band,
                "tenure_months": tenure,
                "failed_recharges_6m": failed_count,
                "segment": segment,
                "churn_probability": saved_probability,
            }

            generated = generate_brief(facts, retrieved)

            record = {
                "subscriber_id": subscriber_id,
                "facts": facts,
                "status": generated["status"],
                "attempts": generated["attempts"],
                "brief": generated["brief"],
            }

            if generated["status"] != "valid":
                record["error"] = generated.get("error")

            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            results.append(record)

            print(
                f"{subscriber_id}: {band} | "
                f"failed={failed_count} | "
                f"segment={segment} | "
                f"status={generated['status']} | "
                f"attempts={generated['attempts']}"
            )

    print("\nRetention brief generation summary")
    print("-----------------------------------")
    print(f"Subscribers processed: {len(results)}")
    print(f"Valid briefs: {sum(r['status'] == 'valid' for r in results)}")
    print(f"Manual review: {sum(r['status'] == 'manual_review' for r in results)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()