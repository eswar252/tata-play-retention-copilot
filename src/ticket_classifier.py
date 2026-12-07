
"""Compare weak, zero-shot, and few-shot ticket classification prompts."""

import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mock_llm
from src.llm_client import call_llm, reset_client_stats


DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")

LABELS = {"billing", "signal", "plan_change", "cancellation"}


def build_few_shot_examples(examples):
    """Format the 13 labeled examples in the format expected by the mock."""
    return "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )


def make_classifier_chain(system_prompt):
    """Build a LangChain classification chain using the shared LLM client."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket}"),
        ]
    )

    def invoke_model(prompt_value):
        """Convert LangChain messages and call the configured LLM."""
        messages = []
        for message in prompt_value.to_messages():
            role = {
                "system": "system",
                "human": "user",
                "ai": "assistant",
            }[message.type]
            messages.append({"role": role, "content": message.content})

        return call_llm(messages, temperature=0.0, max_tokens=100)

    return prompt | invoke_model | StrOutputParser()


def main():
    """Run all three classification experiments and save their predictions."""

    tickets = pd.read_csv(DATA_DIR / "tickets.csv")
    examples = pd.read_csv(DATA_DIR / "few_shot_examples.csv")

    readable = tickets[
        tickets["text"].notna()
        & tickets["text"].astype(str).str.strip().ne("...")
    ].copy()

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    strong_prompt = """TICKET CLASSIFIER
You are a customer support ticket classification assistant.
Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.
Choose the single best matching category.
Do not create new labels.
Respond with only the label and nothing else."""

    few_shot_prompt = (
        strong_prompt
        + "\n\nHere are labeled examples:\n\n"
        + build_few_shot_examples(examples)
    )

    experiments = {
        "weak": weak_prompt,
        "zero_shot": strong_prompt,
        "few_shot": few_shot_prompt,
    }

    results = readable[["ticket_id", "true_category"]].copy()

    for experiment_name, system_prompt in experiments.items():
        print(f"\nRunning {experiment_name} classification...")

        mock_llm.reset()
        reset_client_stats()

        chain = make_classifier_chain(system_prompt)

        predictions = []
        for ticket in readable["text"]:
            prediction = chain.invoke({"ticket": str(ticket)}).strip().lower()
            predictions.append(prediction)

        results[experiment_name] = predictions

        valid_count = results[experiment_name].isin(LABELS).sum()
        correct_count = (
            results[experiment_name] == results["true_category"]
        ).sum()
        accuracy = correct_count / len(results)

        print(f"Readable tickets: {len(results)}")
        print(f"Valid labels: {valid_count}/{len(results)}")
        print(f"Correct predictions: {correct_count}/{len(results)}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Recovered rate limits: {call_llm.__globals__['RECOVERED_RATE_LIMITS']}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    output_path = OUTPUT_DIR / "ticket_classification.csv"
    results.to_csv(output_path, index=False)

    print(f"\nSaved predictions to {output_path}")
    print("\nFew-shot misclassified tickets:")
    wrong = results[results["few_shot"] != results["true_category"]]
    print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()
