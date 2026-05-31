"""FastAPI server exposing /ingest, /query, and /health endpoints."""
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from config import DOCS_DIR, EMBEDDING_MODEL
from ingest import get_conn, ingest_file, setup_db
from query import ask

app = FastAPI(title="Zoning RAG API")

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


class QueryRequest(BaseModel):
    question: str


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".md"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    os.makedirs(DOCS_DIR, exist_ok=True)
    dest = os.path.join(DOCS_DIR, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    model = get_model()
    conn = get_conn()
    setup_db(conn)
    ingest_file(dest, model, conn)
    conn.close()

    return {"message": f"Ingested {file.filename}"}


@app.post("/query")
async def query_documents(req: QueryRequest):
    return ask(req.question)


@app.get("/health")
async def health():
    return {"status": "ok"}
