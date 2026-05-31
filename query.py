"""Retrieve relevant chunks and generate an answer with Claude."""
import sys

import anthropic
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

from config import ANTHROPIC_API_KEY, DATABASE_URL, EMBEDDING_MODEL, TOP_K


def get_conn():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def retrieve(question: str, model: SentenceTransformer, conn, top_k: int = TOP_K) -> list[dict]:
    embedding = model.encode(question).tolist()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT filename, chunk_index, content,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding, embedding, top_k),
        )
        rows = cur.fetchall()
    return [
        {"filename": r[0], "chunk_index": r[1], "content": r[2], "similarity": r[3]}
        for r in rows
    ]


def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['filename']}, chunk {c['chunk_index']}]\n{c['content']}"
        for c in chunks
    )
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a zoning expert assistant. Answer the question using only the "
                    "provided context. If the answer is not in the context, say so clearly.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                ),
            }
        ],
    )
    return message.content[0].text


def ask(question: str) -> dict:
    model = SentenceTransformer(EMBEDDING_MODEL)
    conn = get_conn()
    chunks = retrieve(question, model, conn)
    conn.close()

    if not chunks:
        return {"answer": "No documents indexed yet. Run ingest.py first.", "sources": []}

    answer = generate_answer(question, chunks)
    sources = [
        {"filename": c["filename"], "similarity": round(float(c["similarity"]), 4)}
        for c in chunks
    ]
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the setback requirements?"
    result = ask(question)
    print("\nAnswer:", result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  {s['filename']} (similarity: {s['similarity']})")
