# Quran Ayah RAG Engine

A high-performance, ML-focused Retrieval-Augmented Generation (RAG) engine for semantic Quranic search.

## Architecture
- **Retriever (ML Layer)**: Dual-stage pipeline using Bi-Encoders (`paraphrase-multilingual-MiniLM-L12-v2`) and Cross-Encoders (`ms-marco-MiniLM-L-6-v2`).
- **Orchestrator**: Node.js Express server interfacing with Groq (Llama 3.3).
- **Database**: Semantic Vector Index (FAISS) built from `Buraaq/quran-md-words`.

## Setup
1. **Install Python Deps**: `pip install -r requirements.txt`
2. **Install Node Deps**: `npm install`
3. **Build Index**: `npm run index`
4. **Start Search Service**: `python search_engine.py`
5. **Start API Engine**: `npm start`

## Endpoints
- `POST /api/find-ayahs`: Takes a plain text query and returns semantically ranked ayahs with relevance notes.

## Performance
See [PERFORMANCE_REPORT.md](./PERFORMANCE_REPORT.md) for detailed semantic similarity metrics and Ragas benchmarks.
