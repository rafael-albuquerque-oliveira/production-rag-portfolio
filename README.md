# Enterprise RAG System: Hybrid Search & Observability

This repository demonstrates a production-grade Retrieval-Augmented Generation (RAG) system built from scratch. Rather than relying on heavy abstractions (like LangChain), this project implements explicit vector generation and advanced retrieval strategies to ensure low latency, strict factual grounding, and full observability.

## Architecture & Engineering Decisions

1. **Explicit Vector Ingestion:** Bypassed framework "magic" to explicitly generate both dense and sparse embeddings using `fastembed`.
2. **Hybrid Search with RRF:** Utilized Qdrant's `models.Fusion.RRF` (Reciprocal Rank Fusion) to combine semantic search (Dense) with keyword search (BM25), effectively solving the "domain jargon" problem.
3. **Cross-Encoder Reranking:** Implemented `ms-marco-MiniLM-L-6-v2` to rerank the top hybrid results, ensuring only the highest-quality context is fed into the LLM.
4. **Strict Grounding:** Zero-temperature prompts enforcing `[doc:X]` strict citations to eliminate LLM hallucinations.
5. **Observability & Tracing:** Integrated **Langfuse** to monitor Time-To-First-Token (TTFT), trace end-to-end latency, track token costs, and collect user feedback.
6. **Robust API:** Wrapped in a FastAPI asynchronous server with strict Pydantic validation.

## Tech Stack

* **Vector Database:** Qdrant (Local In-Memory for demonstration)
* **Embeddings:** `BAAI/bge-small-en-v1.5` (Dense) & `Qdrant/bm25` (Sparse)
* **LLM:** Qwen 27B / Mixtral 8x7B (via Groq API for ultra-low latency)
* **Observability:** Langfuse
* **Backend:** FastAPI, Uvicorn, Pydantic

## How to Run

1. Clone the repository and create a virtual environment (`.venv`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Copy .env.example to .env and add your API keys (Groq and Langfuse).
4. Run the FastAPI server (forcing the virtual environment context):
   ```bash
   python -m uvicorn api.main:app
5. Access the interactive Swagger UI at http://localhost:8000/docs.
