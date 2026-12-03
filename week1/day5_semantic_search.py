from sentence_transformers import SentenceTransformer, util

# Small English model (~90 MB), downloaded once and cached
model = SentenceTransformer("all-MiniLM-L6-v2")

faqs = [
    "How do I reset my password?",
    "When will my package arrive?",
    "Can I get a refund?",
    "How do I change my shipping address?",
    "Do you ship internationally?",
    "My account is locked",
]

faq_embeddings = model.encode(faqs)  # one vector per FAQ
print("Shape:", faq_embeddings.shape)  # (6, 384) -> 6 texts, 384 numbers each
print("First 5 numbers:", faq_embeddings[0][:5])


def search(query: str, top_k: int = 3) -> None:
    """Print the FAQs closest in meaning to the query."""
    query_embedding = model.encode(query)
    scores = util.cos_sim(query_embedding, faq_embeddings)[0]  # one score per FAQ
    best = scores.argsort(descending=True)[:top_k]  # indexes, highest first
    print(f"\n>>> {query}")
    for i in best:
        print(f"  {scores[i]:.2f}  {faqs[i]}")


if __name__ == "__main__":
    search("I can't sign in")
    search("Where is my stuff?")
    search("I want my money back")
