import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

load_dotenv(override=True)
client = genai.Client()
llm_model = os.environ["GEMINI_MODEL"]
embedder = SentenceTransformer("all-MiniLM-L6-v2")
THRESHOLD = 0.20

# Reading my notes
with open("week2/data/notes.md", "r", encoding="utf-8") as file:
    notes = file.read()
    notes_list = [parag.strip() for parag in notes.split("\n\n") if parag.strip()]

# divide file in chunks
note_embeddings = embedder.encode(notes_list)

SYSTEM_INSTRUCTION = """"Answer the question using ONLY the notes inside <context></context>.You should use the cite the paragrap number where the answer is taken and you should order the structure of the answer like this "Paragraph [number][answer]". If the answer is not in the context, reply exacty:"Not in my notes." """


def retrieve(question: str, top_k: int = 2) -> tuple[int | str] | None:
    """Returns the number of paragraph thAt use to answer the QUESTION"""
    question_embedding = embedder.encode(question)
    scores = util.cos_sim(question_embedding, note_embeddings)[0]
    best = scores.argsort(descending=True)[:top_k]  # most 2 relevants paragraph

    winner = best[0]
    winner_score = scores[winner]

    if winner_score > THRESHOLD:
        return [(i, notes_list[i]) for i in best]
    else:
        return None


def answer(question: str) -> str:
    chunks = retrieve(question)

    # This is made to avoid getting the wrong data into the model, so if it is none it will return this, instead of evaluating and returning the same

    if chunks is None:
        return 'Not in my notes'

    context = "\n".join(f"- [{int(i)}] {chunk}" for i, chunk in chunks)
    # print(context)
    prompt = f'<context>\n{context}\n</context>\n\n<question>{question}</question>'

    response = client.models.generate_content(
        model=llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0,
        ),
    )
    return response.text.strip()


if __name__ == "__main__":
    for q in [
        "What does the temperature?",
        "what is a delimiter",
        "What does a structured output to the model?",
        "Embedding transform text into a vector?",
        "What is a dog?",
    ]:
        print(f">>> {q}\n{answer(q)}\n")
