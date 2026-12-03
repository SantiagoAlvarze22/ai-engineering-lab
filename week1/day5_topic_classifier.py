from sentence_transformers import SentenceTransformer, util

# Small English model (~90 MB), downloaded once and cached
model = SentenceTransformer("all-MiniLM-L6-v2")

topics = {
    "sports": "Football, basketball, athletes, matches and tournaments",
    "technology": "Software, AI, smartphones, startups and gadgets",
    "economy": "Inflation, markets, interest rates, jobs and companies",
}

headlines = [
    "Central bank raises interest rates for the third time this year",
    "New smartphone features a battery that lasts a week",
    "Local team wins the championship after a dramatic final",
    "Startup raises $50 million to build AI coding assistants",
    "Unemployment falls to its lowest level in a decade",
    "Star striker signs a record-breaking contract",
    "Apple's stock jumps after strong quarterly results",  # tricky: tech or economy?
]
THRESHOLD = 0.10
topic_embeddings = model.encode(list(topics.values()))
topic_names = list(topics.keys())

# print("Shape", topic_embeddings.shape)
# print("first 5 numbers:", topic_embeddings[0][:5])


def similarity(headline: str) -> None:
    """Print the Topic closest in meaning to the headlines"""

    headline_embedding = model.encode(headline)

    scores = util.cos_sim(headline_embedding, topic_embeddings)[0]  # One score per topic

    best = scores.argsort(descending=True)  # descending order or best similarities

    print(f"\n>>> {headline}")

    winner = best[0]  # POSITION of the winning topic
    winner_score = scores[winner]  # its score

    if winner_score > THRESHOLD:
        print(f"{winner_score:.2f} {topic_names[winner]}")
    else:
        print(f"{winner_score:.2f}  unclear")


if __name__ == "__main__":
    for headline in headlines:
        similarity(headline)
