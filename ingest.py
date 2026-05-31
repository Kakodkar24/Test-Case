"""Load PDFs/text from docs/, chunk, embed, and store in pgvector."""
import glob
from pathlib import Path

import psycopg2
import pypdf
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATABASE_URL,
    DOCS_DIR,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
)


def get_conn():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def setup_db(conn):
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({EMBEDDING_DIM})
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS documents_embedding_idx
            ON documents USING hnsw (embedding vector_cosine_ops)
        """)
        conn.commit()


def extract_text(filepath: str) -> str:
    if filepath.endswith(".pdf"):
        reader = pypdf.PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + CHUNK_SIZE]))
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if c.strip()]


def ingest_file(filepath: str, model: SentenceTransformer, conn):
    filename = Path(filepath).name
    text = extract_text(filepath)
    chunks = chunk_text(text)
    embeddings = model.encode(chunks, show_progress_bar=True)

    with conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE filename = %s", (filename,))
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                "INSERT INTO documents (filename, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
                (filename, idx, chunk, embedding.tolist()),
            )
        conn.commit()
    print(f"Ingested {len(chunks)} chunks from {filename}")


def ingest_all():
    model = SentenceTransformer(EMBEDDING_MODEL)
    conn = get_conn()
    setup_db(conn)

    patterns = [f"{DOCS_DIR}/*.pdf", f"{DOCS_DIR}/*.txt", f"{DOCS_DIR}/*.md"]
    files = [f for p in patterns for f in glob.glob(p)]

    if not files:
        print(f"No documents found in {DOCS_DIR}/  — drop PDF/TXT files there and re-run.")
        return

    for filepath in files:
        ingest_file(filepath, model, conn)

    conn.close()
    print("Ingestion complete.")


if __name__ == "__main__":
    ingest_all()
