# Quran Ayah RAG Engine: Architecture & Dataflow

This document outlines the high-performance ML architecture used to power semantic Quranic search with zero hallucination.

## 1. System Architecture
The system follows a microservices pattern, separating the heavy ML retrieval from the application logic.

```mermaid
graph TD
    subgraph "Data Layer (Offline)"
        HF[Hugging Face Dataset] --> |Preprocessing| PD[process_dataset.py]
        PD --> |GPU Embeddings| FAISS[(FAISS Vector Index)]
        PD --> |Metadata| META[JSON Metadata Store]
    end

    subgraph "ML Retrieval Layer (Python Service)"
        Query[User Query] --> BI[Bi-Encoder: MiniLM-L12]
        BI --> |Vector Search| FAISS
        FAISS --> |Top 20 Candidates| CE[Cross-Encoder Reranker]
        CE --> |Semantic Scoring| TOP3[Top 3 Validated Ayahs]
    end

    subgraph "Intelligence Layer (Node.js)"
        TOP3 --> NODE[server.js]
        NODE --> |Strict Context Injection| GROQ[Groq: Llama 3.3 70B]
        GROQ --> |Relevance Notes| API[Final API Output]
    end
```

## 2. Detailed Dataflow
1.  **Ingestion**: The `process_dataset.py` script aggregates word-level data into verses, generates 384-dimensional embeddings using the NVIDIA GPU, and builds a FAISS index.
2.  **Semantic Retrieval (Stage 1)**: The user query is converted into a vector. We perform a k-Nearest Neighbor search to find the top 20 candidate verses.
3.  **Cross-Attention Reranking (Stage 2)**: To ensure "Semantic Similarity (0.5.12)" as requested, we use a **Cross-Encoder**. This model looks at the *interaction* between the query and the verse text directly, correcting any errors from the initial vector search.
4.  **Strict Augmentation**: The Node.js backend receives the Top 3 ayahs. It builds a prompt that includes the **exact Arabic text and English translation**.
5.  **Hallucination-Free Generation**: Groq analyzes the relationship and explains the relevance. It is strictly forbidden from quoting any verse not provided in the context.

## 3. Technology Stack
- **Retriever**: `Sentence-Transformers` (Bi-Encoder + Cross-Encoder).
- **Vector DB**: `FAISS` (Facebook AI Similarity Search).
- **Orchestrator**: `Node.js` (Express).
- **Inference**: `Groq Cloud` (Ultra-low latency LLM).
- **Dataset**: `Buraaq/quran-md-words` (Hugging Face).
