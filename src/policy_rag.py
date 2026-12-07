
"""Retrieval-augmented policy assistant using ChromaDB."""

from pathlib import Path
from src.llm_client import call_llm, reset_client_stats
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import re
import pandas as pd
import mock_llm

POLICY_DIR = Path("data/policies")


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks of the specified character size."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


def load_policy_chunks(size=400, overlap=60):
    """Load all policy documents and return their chunks with metadata."""
    all_chunks = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(text, size=size, overlap=overlap)

        for chunk_number, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{file_path.stem}_{chunk_number}",
                "source": file_path.name,
                "chunk": chunk_number,
                "text": chunk,
            })

    return all_chunks


if __name__ == "__main__":
    size = 400
    overlap = 60

    chunks = load_policy_chunks(size=size, overlap=overlap)

    print("Total chunks:", len(chunks))

    print("Total policy documents:", len(list(POLICY_DIR.glob("*.txt"))))
    print("Total chunks:", len(chunks))

    print("\nChunks per policy:")
    for source in sorted({item["source"] for item in chunks}):
        count = sum(item["source"] == source for item in chunks)
        print(f"{source}: {count}")

    print("\nFirst chunk preview:")
    print(chunks[0]["text"])


def build_vector_store(size=400, overlap=60):
    """Create an in-memory ChromaDB collection with cosine distance."""
    chunks = load_policy_chunks(size=size, overlap=overlap)

    client = chromadb.Client()

    collection = client.create_collection(
        name=f"tataplay_policies_{size}_{overlap}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        ),
    )

    collection.add(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"],
            }
            for item in chunks
        ],
    )

    return client, collection


def retrieve(query, collection, k=3):
    """Retrieve the top-k policy chunks with cosine similarity scores."""
    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1.0 - distance,
            "text": document,
        })

    return retrieved


def keyword_baseline(question, policy_documents):
    """Rank policy documents by shared non-stopword count."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    words -= mock_llm.STOP

    scores = {}

    for filename, text in policy_documents.items():
        policy_words = set(re.findall(r"[a-z]+", text.lower()))
        scores[filename] = len(words & policy_words)

    # Alphabetical order resolves ties.
    return sorted(
        scores,
        key=lambda filename: (-scores[filename], filename),
    )[0]


def evaluate_retrieval(collection):
    """Evaluate semantic retrieval and keyword baseline on 16 questions."""
    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    policy_documents = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }

    rows = []

    for row in evaluation.itertuples(index=False):
        results = retrieve(row.question, collection, k=3)

        top1 = results[0]
        retrieved_sources = [item["source"] for item in results]

        answerable = pd.notna(row.expected_file) and str(row.expected_file).strip() != ""

        rows.append({
            "question": row.question,
            "expected_file": row.expected_file if answerable else "",
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "hit_at_3": (
                row.expected_file in retrieved_sources if answerable else False
            ),
            "keyword_top1": keyword_baseline(
                row.question, policy_documents
            ),
            "answerable": answerable,
        })

    results_df = pd.DataFrame(rows)

    answerable_rows = results_df[results_df["answerable"]]
    unanswerable_rows = results_df[~results_df["answerable"]]

    print("\nSemantic retrieval evaluation")
    print("Total questions:", len(results_df))
    print("Answerable questions:", len(answerable_rows))
    print(
        "Top-1 correct:",
        (
            answerable_rows["top1_source"]
            == answerable_rows["expected_file"]
        ).sum(),
        "/",
        len(answerable_rows),
    )
    print(
        "Top-3 correct:",
        answerable_rows["hit_at_3"].sum(),
        "/",
        len(answerable_rows),
    )

    print("\nAnswerable top-1 similarity:")
    print("Minimum:", round(answerable_rows["top1_similarity"].min(), 3))
    print("Maximum:", round(answerable_rows["top1_similarity"].max(), 3))
    print("Mean:", round(answerable_rows["top1_similarity"].mean(), 3))

    print("\nUnanswerable top-1 similarity:")
    print(
        unanswerable_rows[
            ["question", "top1_source", "top1_similarity"]
        ].to_string(index=False)
    )

    keyword_correct = (
        answerable_rows["keyword_top1"]
        == answerable_rows["expected_file"]
    ).sum()

    print("\nKeyword baseline top-1 correct:", keyword_correct, "/ 12")

    print("\nDetailed retrieval results:")
    print(
        results_df[
            [
                "expected_file",
                "top1_source",
                "top1_similarity",
                "hit_at_3",
                "keyword_top1",
            ]
        ].to_string(index=False)
    )

    return results_df


def answer(question, collection, threshold=0.32):
    """Answer from retrieved policy context or return a safe fallback."""
    results = retrieve(question, collection, k=3)

    if results[0]["similarity"] < threshold:
        return "I don't have enough information to answer that.", results

    context_parts = []

    for item in results:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    system_message = """POLICY ASSISTANT
Answer the customer's question using only the supplied policy context.
Do not use outside knowledge or invent policy details.
If the context does not contain the answer, respond exactly:
I don't have enough information to answer that."""

    user_message = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    response = call_llm(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
        max_tokens=300,
    )

    return response.strip(), results


def evaluate_answers(collection):
    """Compare threshold-protected answers with ungrounded model answers."""
    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    grounded_prompt = """POLICY ASSISTANT
Answer the question using only the supplied policy context.
If the answer is not present, respond exactly:
I don't have enough information to answer that."""

    rows = []

    for row in evaluation.itertuples(index=False):
        grounded_answer, retrieved = answer(row.question, collection)

        # Deliberately ungrounded baseline: no retrieval threshold or context.
        ungrounded_answer = call_llm(
            [
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer the question.",
                },
                {"role": "user", "content": row.question},
            ],
            temperature=0.0,
            max_tokens=300,
        ).strip()

        rows.append({
            "question": row.question,
            "expected_file": (
                row.expected_file
                if pd.notna(row.expected_file)
                else ""
            ),
            "top1_source": retrieved[0]["source"],
            "top1_similarity": retrieved[0]["similarity"],
            "hit_at_3": (
                row.expected_file in [item["source"] for item in retrieved]
                if pd.notna(row.expected_file)
                else False
            ),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        })

    result_df = pd.DataFrame(rows)

    output_path = Path("outputs/rag_eval.csv")
    output_path.parent.mkdir(exist_ok=True)
    result_df.to_csv(output_path, index=False)

    fallback = "I don't have enough information to answer that."

    print("\nGrounded RAG evaluation")
    print("Total questions:", len(result_df))
    print(
        "Unanswerable questions correctly refused:",
        (
            result_df.loc[
                result_df["expected_file"] == "",
                "grounded_answer",
            ] == fallback
        ).sum(),
        "/ 4",
    )

    print("\nGrounded answers:")
    print(
        result_df[
            ["question", "grounded_answer"]
        ].to_string(index=False)
    )

    print("\nUngrounded answers:")
    print(
        result_df[
            ["question", "ungrounded_answer"]
        ].to_string(index=False)
    )

    print("\nSaved:", output_path)

    return result_df


def compare_chunk_sizes():
    """Compare retrieval and answer quality for 400/60 and 200/30 chunks."""

    evaluation = pd.read_csv("data/raw/policy_eval.csv")
    answerable = evaluation[
        evaluation["expected_file"].notna()
        & evaluation["expected_file"].astype(str).str.strip().ne("")
    ]

    configurations = [
        (400, 60),
        (200, 30),
    ]

    for size, overlap in configurations:
        print(f"\n--- Chunk size {size}, overlap {overlap} ---")

        client, collection = build_vector_store(size, overlap)
        print("Total chunks:", collection.count())

        retrieval_hits = 0
        answer_hits = 0

        for row in answerable.itertuples(index=False):
            retrieved = retrieve(row.question, collection, k=3)

            if row.expected_file in [item["source"] for item in retrieved]:
                retrieval_hits += 1

            response, _ = answer(row.question, collection)

            if str(row.expected_fact).lower() in response.lower():
                answer_hits += 1

        print(f"Correct policy retrieved in top 3: {retrieval_hits}/12")
        print(f"Grounded answers containing expected fact: {answer_hits}/12")

