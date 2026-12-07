
"""Extract and validate structured information from all support tickets."""

import json
import sys
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mock_llm
from src.llm_client import call_llm, reset_client_stats


DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")


class TicketRecord(BaseModel):
    """Validated structured fields extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation():
    """Demonstrate Pydantic coercion and validation failures."""

    print("\nPydantic validation demonstrations:")

    valid = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True,
    )
    print("String urgency '3' converted to:", valid.urgency)
    print("Converted type:", type(valid.urgency).__name__)

    invalid_examples = [
        {
            "subscriber_id": "TP00001",
            "category": "billing",
            "urgency": 9,
            "wants_refund": True,
        },
        {
            "subscriber_id": "TP00001",
            "category": "Billing Issue",
            "urgency": 3,
            "wants_refund": True,
        },
    ]

    for example in invalid_examples:
        try:
            TicketRecord(**example)
        except ValidationError as exc:
            for error in exc.errors():
                print(
                    "Rejected field:",
                    error["loc"][0],
                    "| Error type:",
                    error["type"],
                )


def build_extraction_chain():
    """Build a LangChain prompt and Pydantic parser chain."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    system_prompt = """TICKET EXTRACTOR
Extract the required fields from the customer support ticket.
Use null when the subscriber ID is not available.
Category must be billing, signal, plan_change, cancellation, or other.
Urgency must be an integer from 1 to 5.
wants_refund must be true or false.
Return only the structured JSON record.

{format_instructions}"""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    def invoke_model(prompt_value):
        """Send LangChain messages to the shared LLM client."""
        messages = []
        for message in prompt_value.to_messages():
            role = {
                "system": "system",
                "human": "user",
                "ai": "assistant",
            }[message.type]

            messages.append(
                {"role": role, "content": message.content}
            )

        return call_llm(messages, temperature=0.0, max_tokens=300)

    chain = prompt | invoke_model | parser
    return prompt, parser, chain


def extract_one(ticket, prompt, parser, chain):
    """Extract one ticket and retry validation failures up to two times."""

    prompt_value = prompt.invoke({"ticket": ticket})
    messages = [
        {
            "role": {
                "system": "system",
                "human": "user",
                "ai": "assistant",
            }[message.type],
            "content": message.content,
        }
        for message in prompt_value.to_messages()
    ]

    for attempt in range(1, 4):
        try:
            if attempt == 1:
                record = chain.invoke({"ticket": ticket})
            else:
                response = call_llm(
                    messages,
                    temperature=0.0,
                    max_tokens=300,
                )
                record = parser.parse(response)

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record.model_dump(),
            }

        except (OutputParserException, ValidationError) as exc:
            if attempt == 3:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None,
                }

            # Preserve the failed model response in the conversation.
            bad_response = getattr(exc, "llm_output", None)
            if bad_response is None:
                bad_response = str(exc)

            messages.append(
                {"role": "assistant", "content": bad_response}
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        + str(exc)
                        + "\nPlease correct the response and return valid JSON."
                    ),
                }
            )

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None,
    }


def main():
    """Process all 150 tickets and save validated extraction results."""

    demonstrate_validation()

    tickets = pd.read_csv(DATA_DIR / "tickets.csv")
    prompt, parser, chain = build_extraction_chain()

    mock_llm.reset()
    reset_client_stats()

    OUTPUT_DIR.mkdir(exist_ok=True)

    output_path = OUTPUT_DIR / "ticket_extractions.jsonl"

    results = []

    with output_path.open("w", encoding="utf-8") as output_file:
        for row in tickets.itertuples(index=False):
            result = extract_one(
                str(row.text),
                prompt,
                parser,
                chain,
            )

            item = {
                "ticket_id": row.ticket_id,
                **result,
            }

            results.append(item)
            output_file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    summary = pd.DataFrame(results)

    print("\nExtraction results:")
    print("Total tickets:", len(summary))
    print("Valid:", (summary["status"] == "valid").sum())
    print("Manual review:", (summary["status"] == "manual_review").sum())

    print("\nAttempts distribution:")
    print(summary["attempts"].value_counts().sort_index().to_string())

    print("\nRecovered rate limits:", call_llm.__globals__["RECOVERED_RATE_LIMITS"])
    print("Total mock API calls:", mock_llm._state["calls"])
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
