# Zoning RAG

Retrieval-Augmented Generation system for zoning documents. Upload PDFs or text files, then ask natural-language questions answered using Claude.

## Stack

- **Embeddings** — `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally)
- **Vector store** — PostgreSQL with `pgvector` (HNSW index, cosine similarity)
- **Generation** — Anthropic Claude (`claude-opus-4-8`)
- **API** — FastAPI

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Fill in DATABASE_URL and ANTHROPIC_API_KEY in .env

# 3. Ensure your Postgres has pgvector installed
# CREATE EXTENSION vector;  (run once as superuser)
```

## Usage

### Ingest documents

Drop PDF or TXT files into `docs/` then run:

```bash
python ingest.py
```

Or upload via API:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@path/to/zoning-code.pdf"
```

### Ask a question

```bash
python query.py "What are the setback requirements for residential zones?"
```

Or via API:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the maximum building height in R1 zones?"}'
```

### Start the API server

```bash
uvicorn app:app --reload
```

API docs available at `http://localhost:8000/docs`.

## Project structure

```
├── config.py        # Settings loaded from .env
├── ingest.py        # Document loading, chunking, embedding, and DB storage
├── query.py         # Retrieval + Claude generation pipeline
├── app.py           # FastAPI endpoints (/ingest, /query, /health)
├── requirements.txt
├── .env.example
└── docs/            # Place your PDF/TXT zoning documents here
```
