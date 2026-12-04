import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

load_dotenv(override=True)
client = genai.Client()
llm_model = os.environ["GEMINI_MODEL"]
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Phase 1: knowledge base, already split into small chunks
documents = [
    "Savings accounts at NovaBank have no monthly fee and pay 4% annual interest.",
    "To open an account you need a valid ID and to be at least 18 years old.",
    "International transfers take 2 to 3 business days and cost 5 USD.",
    "Debit cards can be blocked instantly from the mobile app under Settings > Cards.",
    "Customer support is available 24/7 by phone and from 8am to 8pm by chat.",
    "Loans require a credit history of at least 12 months.",
]
doc_embeddings = embedder.encode(documents)  # embed every chunk once

SYSTEM_INSTRUCTION = """You answer customer questions about NovaBank.
Use ONLY the information inside <context></context>.
If the answer is not in the context, reply exactly: "I don't have that information." """


def retrieve(question: str, top_k: int = 2) -> list[str]:
    """Return the top_k chunks most similar to the question."""
    question_embedding = embedder.encode(question)
    scores = util.cos_sim(question_embedding, doc_embeddings)[0]
    best = scores.argsort(descending=True)[:top_k]
    return [documents[i] for i in best]  # positions -> texts


def answer(question: str) -> str:
    """Phase 2: retrieve context, build the prompt and ask the LLM."""
    chunks = retrieve(question)
    context = "\n".join(f"- {chunk}" for chunk in chunks)
    prompt = f"<context>\n{context}\n</context>\n\n<question>{question}</question>"

    response = client.models.generate_content(
        model=llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0,  # factual answers: one right answer
        ),
    )
    return response.text.strip()


if __name__ == "__main__":
    for q in [
        "How long does a transfer abroad take?",
        "I lost my card, what do I do?",
        "Do you offer crypto trading?",
    ]:
        print(f">>> {q}\n{answer(q)}\n")
