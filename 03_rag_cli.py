"""
03_rag_cli.py
-------------
Goal: the Week 1 deliverable. A retrieval-augmented CLI that answers questions
using only the documents in ./docs.

Pipeline (this is RAG in full):
  load docs -> split into chunks -> embed -> store in a vector DB
  question -> embed -> retrieve nearest chunks -> stuff into a prompt -> Claude answers

The chunking here is deliberately naive (split on blank lines). In Week 2 and 3
you will replace this with proper chunking strategies and then *measure* which
one retrieves best. That measurement step is your differentiator.

Run:  uv run 03_rag_cli.py
Needs ANTHROPIC_API_KEY in .env. Embeddings run locally, so they are free.
"""

import glob
import os

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL = "claude-sonnet-4-6"
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = Anthropic()


def load_chunks(folder: str = "docs") -> list[dict]:
    """Split every .txt file into paragraph chunks."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for i, para in enumerate(paragraphs):
            chunks.append({"id": f"{name}-{i}", "text": para, "source": name})
    return chunks


def build_index(chunks: list[dict]):
    """Embed chunks and load them into an in-memory Chroma collection."""
    collection = chromadb.Client().get_or_create_collection("docs")
    embeddings = embedder.encode(
        [c["text"] for c in chunks], normalize_embeddings=True
    ).tolist()
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    return collection


def retrieve(collection, query: str, k: int = 3) -> list[tuple[str, dict]]:
    q = embedder.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q, n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def answer(query: str, contexts: list[tuple[str, dict]]) -> str:
    context_block = "\n\n".join(f"[{meta['source']}] {doc}" for doc, meta in contexts)
    prompt = (
        "Answer the question using only the context below. "
        "Cite the source filename in square brackets after each claim. "
        "If the context does not contain the answer, say so plainly.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}"
    )
    resp = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def main():
    chunks = load_chunks()
    collection = build_index(chunks)
    print(f"Indexed {len(chunks)} chunks from ./docs.")
    print("Ask a question about renewable energy. Ctrl-C or empty line + Enter to quit.\n")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break
        contexts = retrieve(collection, query)
        print("\n" + answer(query, contexts) + "\n")


if __name__ == "__main__":
    main()
