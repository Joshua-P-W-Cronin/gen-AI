"""
02_semantic_search.py
---------------------
Goal: see that "semantic search" is just nearest vectors. No vector database,
no magic.

  - An embedding model turns text into a vector (here, 384 numbers).
  - Similar meanings land near each other in that space.
  - "Search" = embed the query, then rank documents by cosine similarity.
  - When vectors are unit-normalised, cosine similarity is just the dot product.

Once this clicks, a vector database (script 3) is only a faster, persistent
version of the three lines of numpy below.

Run:  uv run 02_semantic_search.py
First run downloads a small model (~90 MB), then it is cached locally.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

DOCS = [
    "Solar panels turn sunlight into electricity and generate most at midday.",
    "Wind turbines produce power that scales with the cube of wind speed.",
    "Hydropower is dispatchable and can be ramped up or down on demand.",
    "Batteries store surplus energy and release it during evening demand peaks.",
    "Pumped storage pumps water uphill when prices are low and releases it later.",
]

# Encode once. normalize_embeddings=True gives unit vectors, so dot == cosine.
doc_embeddings = model.encode(DOCS, normalize_embeddings=True)  # shape (N, 384)


def search(query: str, k: int = 3):
    q = model.encode([query], normalize_embeddings=True)[0]  # shape (384,)
    scores = doc_embeddings @ q  # cosine similarity for every doc, shape (N,)
    top = np.argsort(scores)[::-1][:k]  # indices of the k highest scores
    return [(DOCS[i], float(scores[i])) for i in top]


if __name__ == "__main__":
    for query in ["how do I cover evening power demand", "what generation can I control"]:
        print(f"\nQuery: {query}")
        for doc, score in search(query):
            print(f"  {score:.3f}  {doc}")
